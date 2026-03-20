"""
eeg_transformer_training.py

Pure training logic: data splitting, model construction, train/eval loops,
optuna tuning, and result aggregation.

All user-facing console output lives in eeg_transformer_console.py.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from .eeg_transformer_dataset import EEGDataset, SlidingWindowDataset

from .eeg_transformer_config import NotebookConfig, build_output_dir, build_models_dir
from .eeg_transformer_data import build_run_subjects_from_loaded
from .eeg_transformer_model import build_model_from_config
from .performance_utils import torch_accuracy_score, torch_f1_score, calculate_all_metrics
from .eeg_transformer_console import (
    print_training_header, print_epoch, print_early_stop, print_training_complete,
    print_subjects_list, print_subject_start, print_tuning_start, print_tuning_result,
    print_param_source, print_mixed_final_eval, print_external_test,
    print_nan_warning, print_subject_ranking_header, print_vram_usage,
)
from .checkpointing import save_checkpoint
from .ema import ModelEMA
from .eeg_transformer_reports import (
    save_confusion_matrix_epoch, save_training_curves, plot_ranked_accuracy,
)
from .live_metrics_store import write_live_metrics

def compute_stratified_indices(labels: torch.Tensor, test_size: float, seed: int):
    """Stratified index calculation using only PyTorch for zero-copy splitting."""
    torch.manual_seed(seed)
    unique_classes = torch.unique(labels)
    train_idx_list, test_idx_list = [], []
    
    for c in unique_classes:
        cls_idx = (labels == c).nonzero(as_tuple=True)[0]
        perm = torch.randperm(len(cls_idx))
        cls_idx = cls_idx[perm]
        
        n_test = int(len(cls_idx) * test_size)
        if n_test == 0 and test_size > 0: n_test = 1
        
        test_idx_list.append(cls_idx[:n_test])
        train_idx_list.append(cls_idx[n_test:])
        
    train_idx = torch.cat(train_idx_list)
    test_idx = torch.cat(test_idx_list)
    
    # Final shuffle
    t_perm = torch.randperm(len(train_idx))
    ts_perm = torch.randperm(len(test_idx))
    
    return train_idx[t_perm], test_idx[ts_perm]

try:
    import optuna
    OPTUNA_AVAILABLE = True
except Exception:
    optuna = None
    OPTUNA_AVAILABLE = False


# ─── Seed / Device ────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    # No np.random.seed here to keep logic pure Torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─── Core epoch loop ──────────────────────────────────────────────────────────

def run_epoch(
    cfg: NotebookConfig,
    model,
    loader,
    optimizer,
    criterion,
    device,
    clip_norm: float,
    train: bool = True,
    use_amp: bool = False,
    debug: bool = False,
    epoch: int = 0,
    output_dir: Path | None = None,
    ema: ModelEMA | None = None,
) -> Tuple[float, float, float, torch.Tensor, torch.Tensor]:
    """Runs one epoch (train or eval) and returns (loss, accuracy, f1, y_true, y_pred)."""
    model.train(train)
    total_loss = 0.0
    all_labels: List[torch.Tensor] = []
    all_preds: List[torch.Tensor] = []

    amp_enabled = use_amp and device.type == "cuda"

    with torch.set_grad_enabled(train):
        for step, (x, y) in enumerate(loader):
            step += 1
            x, y = x.to(device), y.to(device)

            if torch.isnan(x).any():
                print_nan_warning("in input", step)
                continue

            if x.size(2) > cfg.length:
                x = x[:, :, :cfg.length]

            if train:
                optimizer.zero_grad()

            # Forward pass
            if amp_enabled:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(x)
            else:
                logits = model(x)

            # Loss computation (Hierarchical vs Standard)
            if isinstance(logits, tuple):
                l_bin, l_act = [l.float() for l in logits]
                
                # Targets for Level 1 (Rest vs Action)
                y_bin = (y > 0).long()
                
                # We can't use 'criterion(l_bin, y_bin)' if criterion has 3 weights
                if criterion.weight is not None:
                    # Construct 2-class weight: [Weight_Rest, Mean(Weight_Action_Classes)]
                    w_bin = torch.stack([criterion.weight[0], criterion.weight[1:].mean()]).to(l_bin.dtype)
                else:
                    w_bin = None
                
                loss_bin = F.cross_entropy(l_bin, y_bin, weight=w_bin, label_smoothing=cfg.label_smoothing)
                
                # Targets for Level 2 (Elbow vs Hand)
                mask_act = (y > 0)
                if mask_act.any():
                    # y=1 -> 0, y=2 -> 1
                    y_act = (y[mask_act] - 1).long()
                    w_act = criterion.weight[1:].to(l_act.dtype) if criterion.weight is not None else None
                    loss_act = F.cross_entropy(l_act[mask_act], y_act, weight=w_act, label_smoothing=cfg.label_smoothing)
                    loss = loss_bin + loss_act
                else:
                    loss = loss_bin
                
                # Prediction logic
                pred_bin = torch.argmax(l_bin, dim=1)
                pred_act = torch.argmax(l_act, dim=1)
                # If bin=0 -> 0; if bin=1 -> 1 + pred_act
                preds = torch.where(pred_bin == 0, torch.zeros_like(pred_bin), 1 + pred_act)
            else:
                loss = criterion(logits.float(), y)
                preds = torch.argmax(logits, dim=1)

            if train:
                loss.backward()
                has_nan = torch.isnan(loss).any() or any(
                    p.grad is not None and torch.isnan(p.grad).any()
                    for p in model.parameters()
                )
                if has_nan:
                    print_nan_warning("in gradients", step)
                    optimizer.zero_grad()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                    optimizer.step()
                    if ema is not None:
                        ema.update(model)

            total_loss += loss.item()
            all_labels.append(y.detach())
            all_preds.append(preds.detach())

            if debug:
                break

    y_true_all = torch.cat(all_labels)
    y_pred_all = torch.cat(all_preds)
    
    acc = torch_accuracy_score(y_true_all, y_pred_all)
    f1 = torch_f1_score(y_true_all, y_pred_all, num_classes=3)
    
    return (
        total_loss / max(len(loader), 1),
        acc,
        f1,
        y_true_all,
        y_pred_all,
    )


# ─── Data splitting and loaders ───────────────────────────────────────────────

def prepare_split_and_loaders(
    cfg: NotebookConfig,
    data: torch.Tensor, # Base pool dataset
    labels: torch.Tensor, # Base pool labels
    initial_indices: torch.Tensor | None = None, # Optional: only use these indices from the pool
) -> Dict:
    """Prepares split datasets and loaders using zero-copy Subsets to save VRAM."""
    from torch.utils.data import DataLoader, TensorDataset, Subset
    device = get_device()
    
    # Ensure inputs are correctly typed and on device
    data_t = data.to(dtype=torch.float32, device=device)
    labels_t = labels.to(dtype=torch.long, device=device).squeeze()
    
    # If initial_indices provided, we slice the labels to get class distribution for that subset
    base_labels = labels_t[initial_indices] if initial_indices is not None else labels_t
    base_indices = initial_indices if initial_indices is not None else torch.arange(len(labels_t), device=device)

    # 1. Split indices for Test Set
    tv_idx_raw, test_idx_raw = compute_stratified_indices(base_labels, test_size=cfg.test_size, seed=cfg.seed)
    tv_idx = base_indices[tv_idx_raw]
    test_idx = base_indices[test_idx_raw]
    
    # 2. Split Train indices for Validation Set
    train_idx_raw, val_idx_raw = compute_stratified_indices(
        labels_t[tv_idx],
        test_size=cfg.val_size / (1.0 - cfg.test_size),
        seed=cfg.seed
    )
    # Map subset indices back to global pool indices
    train_idx = tv_idx[train_idx_raw]
    val_idx = tv_idx[val_idx_raw]

    # Class weights calculation (using global labels)
    y_train = labels_t[train_idx]
    counts = torch.bincount(y_train, minlength=cfg.num_classes).float()
    class_weights_t = counts.sum() / (cfg.num_classes * torch.clamp(counts, min=1.0))

    # Build eval dataset (no augmentation, full trials) — shared for val & test
    eval_ds = EEGDataset(data_t, labels_t, augment=False, cfg=cfg)

    # Build training dataset — supports SlidingWindow mode
    if getattr(cfg, "sliding_window_enabled", False):
        # Sliding Window: extract sub-windows from each training trial
        # This creates more samples without dirtying the data.
        train_data = data_t[train_idx]
        train_labels = labels_t[train_idx]
        train_set = SlidingWindowDataset(
            train_data, train_labels,
            window_size=getattr(cfg, "sliding_window_size", 700),
            stride=getattr(cfg, "sliding_window_stride", 50),
            augment=True, cfg=cfg,
        )
        print(f"  SlidingWindow: {len(train_set)} windows from {len(train_idx)} trials "
              f"(window={cfg.sliding_window_size}, stride={cfg.sliding_window_stride})")
    else:
        train_ds = EEGDataset(data_t, labels_t, augment=True, cfg=cfg)
        train_set = Subset(train_ds, train_idx)

    val_set = Subset(eval_ds, val_idx)
    test_set = Subset(eval_ds, test_idx)

    # Loader kwargs (Always num_workers=0 for VRAM data)
    loader_kwargs = dict(batch_size=cfg.batch_size, num_workers=0, pin_memory=False)

    # Build Loaders
    train_loader = DataLoader(train_set, shuffle=True,  drop_last=True,  **loader_kwargs)
    val_loader   = DataLoader(val_set,   shuffle=False, drop_last=False, **loader_kwargs)
    test_loader  = DataLoader(test_set,  shuffle=False, drop_last=False, **loader_kwargs)

    return {
        "train_loader": train_loader, "val_loader": val_loader, "test_loader": test_loader,
        "y_train": y_train, "y_val": labels_t[val_idx], "y_test": labels_t[test_idx],
        "class_weights_t": class_weights_t,
        "train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx
    }


# ─── Model + optimizer factory ────────────────────────────────────────────────

def build_training_objects(cfg: NotebookConfig, class_weights_t, params, device):
    # CRITICAL: Always use the latest dropout from params (could be tuned or from .env)
    if "dropout" in params:
        cfg.dropout = float(params["dropout"])
    
    model = build_model_from_config(cfg, device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_t,
        label_smoothing=cfg.label_smoothing,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
        betas=(0.9, 0.999),
        eps=1e-6,
    )

    # LinearWarmup → CosineDecay (Transformers need warmup for stable gradients)
    warmup_epochs = max(5, int(cfg.epochs * getattr(cfg, "warmup_fraction", 0.05)))
    cosine_epochs = max(1, int(cfg.epochs) - warmup_epochs)

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, total_iters=warmup_epochs
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cosine_epochs
            ),
        ],
        milestones=[warmup_epochs],
    )

    return model, criterion, optimizer, scheduler


# ─── Evaluation helper ────────────────────────────────────────────────────────

def evaluate_test_split(model, loader, device):
    """Evaluate a model on a loader and return (y_true, y_pred, y_prob) as Tensors."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)

            if isinstance(logits, tuple):
                l_bin, l_act = logits
                p_bin = F.softmax(l_bin, dim=1)
                p_act = F.softmax(l_act, dim=1)

                pred_bin = torch.argmax(l_bin, dim=1)
                pred_act = torch.argmax(l_act, dim=1)
                batch_preds = torch.where(pred_bin == 0, torch.zeros_like(pred_bin), 1 + pred_act)

                # Hierarchical probabilities in Torch
                prob = torch.zeros((y.size(0), 3), device=device)
                prob[:, 0] = p_bin[:, 0]
                prob[:, 1] = p_bin[:, 1] * p_act[:, 0]
                prob[:, 2] = p_bin[:, 1] * p_act[:, 1]
            else:
                batch_preds = torch.argmax(logits, dim=1)
                prob = F.softmax(logits, dim=1)

            all_labels.append(y)
            all_preds.append(batch_preds)
            all_probs.append(prob)

    return torch.cat(all_labels), torch.cat(all_preds), torch.cat(all_probs)


def _eval_subject(model, data, labels, cfg, device):
    """Evaluate a single subject dataset (raw) with zero copies."""
    if not torch.is_tensor(data):
        data = torch.as_tensor(data).to(device=device, dtype=torch.float32)
    if not torch.is_tensor(labels):
        labels = torch.as_tensor(labels).to(device=device, dtype=torch.long).squeeze()

    loader = DataLoader(TensorDataset(data, labels),
                        batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    y_true, y_pred, _ = evaluate_test_split(model, loader, device)
    return torch_accuracy_score(y_true, y_pred), y_true, y_pred


# ─── Main training loop ───────────────────────────────────────────────────────

def train_model(
    cfg: NotebookConfig,
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    criterion,
    device,
    verbose: bool = True,
    output_dir: Path | None = None,
    checkpoint_every: int = 0,
    debug: bool = False,
):
    history: Dict[str, list] = {
        "train_loss": [], "train_acc": [], "train_f1": [],
        "val_loss": [], "val_acc": [], "val_f1": [], "lr": [],
    }

    best_f1, best_acc = -1.0, -1.0
    best_state = None
    patience_counter = 0
    best_epoch = 0
    final_y_true = final_y_pred = None
    stopped_early = False
    start_time = time.perf_counter()
    global_step = 0

    # EMA — smooth shadow of weights for evaluation
    use_ema = getattr(cfg, "use_ema", False)
    ema = None
    if use_ema:
        ema_decay = getattr(cfg, "ema_decay", 0.999)
        ema = ModelEMA(model, decay=ema_decay, device=device)
        print(f"  EMA enabled (decay={ema_decay})")

    if verbose:
        print_training_header()

    for epoch in range(1, int(cfg.epochs) + 1):
        tr_loss, tr_acc, tr_f1, _, _ = run_epoch(
            cfg=cfg, model=model, loader=train_loader, optimizer=optimizer,
            criterion=criterion, device=device, clip_norm=cfg.clip_norm,
            train=True, use_amp=cfg.use_amp, debug=debug,
            epoch=epoch, output_dir=output_dir, ema=ema
        )
        global_step += len(train_loader)

        # Evaluate with EMA weights if available
        if ema is not None:
            ema.apply(model)

        val_loss, val_acc, val_f1, y_true_ep, y_pred_ep = run_epoch(
            cfg=cfg, model=model, loader=val_loader, optimizer=None,
            criterion=criterion, device=device, clip_norm=cfg.clip_norm,
            train=False, use_amp=cfg.use_amp, debug=debug
        )

        # Restore training weights after EMA evaluation
        if ema is not None:
            ema.restore(model)

        if debug:
            torch.cuda.empty_cache()

        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]

        for key, val in zip(
            ["train_loss", "train_acc", "train_f1", "val_loss", "val_acc", "val_f1", "lr"],
            [tr_loss, tr_acc, tr_f1, val_loss, val_acc, val_f1, lr],
        ):
            history[key].append(val)

        # Save periodic confusion matrix
        cm_interval = 50 if cfg.epochs >= 100 else 10
        if output_dir and not debug and (epoch % cm_interval == 0 or epoch == 1):
            save_confusion_matrix_epoch(cfg, y_true_ep, y_pred_ep,
                                        list(cfg.class_order), epoch, suffix="val", save_npz=False)

        # Best model tracking (save EMA state if available; else training state)
        if val_f1 - best_f1 > cfg.early_stop_min_delta:
            best_f1, best_acc = val_f1, val_acc
            if ema is not None:
                # Save EMA shadow weights as the best model
                best_state = {k: v.cpu().clone() for k, v in ema.state_dict().items()}
            else:
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            best_epoch = epoch
            final_y_true, final_y_pred = y_true_ep, y_pred_ep
            marker = "  ★ Best!"
        else:
            patience_counter += 1
            marker = ""

        if verbose:
            print_epoch(epoch, cfg.epochs, tr_loss, val_loss, tr_acc, val_f1, lr, marker)

        # Checkpoint
        metrics = {
            "epoch": epoch, "best_f1": best_f1, "best_acc": best_acc,
            "train_loss": float(tr_loss), "val_loss": float(val_loss),
            "train_acc": float(tr_acc), "val_acc": float(val_acc),
            "train_f1": float(tr_f1), "val_f1": float(val_f1),
        }
        if output_dir:
            if checkpoint_every > 0 and (epoch % checkpoint_every == 0 or marker):
                save_checkpoint(output_dir, epoch, model, optimizer, history, metrics)
                curves_path = save_training_curves(cfg, history)
                metrics["fig_training_curves"] = str(curves_path)
            write_live_metrics(output_dir, metrics)

        if cfg.save_model_every > 0 and (epoch % cfg.save_model_every == 0 or epoch == cfg.epochs):
            models_dir = build_models_dir(cfg)
            models_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), models_dir / "eeg_transformer_last.pth")

        if debug:
            break

        if patience_counter >= cfg.early_stop_patience:
            stopped_early = True
            if verbose:
                print_early_stop(epoch)
            break

    if best_state:
        model.load_state_dict(best_state)
        model.to(device)

    runtime = float(time.perf_counter() - start_time)
    history.update({"test_loss": history["val_loss"],
                    "test_acc": history["val_acc"],
                    "test_f1": history["val_f1"]})

    if verbose:
        print_training_complete(len(history["train_loss"]), best_epoch, best_acc, best_f1, runtime)

    return {
        "history": history, "best_state": best_state,
        "best_epoch": best_epoch, "last_epoch": len(history["train_loss"]),
        "best_acc": best_acc, "best_f1": best_f1,
        "final_y_true": final_y_true, "final_y_pred": final_y_pred,
        "runtime_sec": runtime, "stopped_early": stopped_early,
    }


def save_run_metadata(cfg: NotebookConfig, record: Dict, mode_name: str, output_dir: Path):
    """Saves final run metadata and metrics to run_metadata.jsonl."""
    # Ensure all metrics are calculated
    if "metrics" not in record and "y_true" in record and "y_pred" in record:
        record["metrics"] = calculate_all_metrics(
            record["y_true"], record["y_pred"],
            num_classes=cfg.num_classes, class_names=cfg.class_order
        )
    
    metrics = record.get("metrics", {})
    
    metadata = {
        "schema_version": cfg.schema_version,
        "model_name": cfg.model_name,
        "run_tag": cfg.run_tag,
        "training_mode": mode_name,
        "subject_id": record.get("subject_id", "mixed"),
        "sampling_rate": record.get("sampling_rate", cfg.preferred_sampling_rate_hz),
        "seed": cfg.seed,
        "device": str(get_device()),
        "n_train": record.get("n_train", 0),
        "n_val": record.get("n_val", 0),
        "n_test": record.get("n_test", 0),
        **metrics,
        "best_epoch": record.get("best_epoch", 0),
        "stopped_early": record.get("stopped_early", False),
        "runtime_sec": round(record.get("runtime_sec", 0.0), 4),
        "status": record.get("status", "success"),
        "param_source": record.get("param_source", "default"),
        "split_strategy": "stratified_train_val_test",
        "val_size": cfg.val_size,
        "test_size": cfg.test_size,
        "split_seed": cfg.split_seed,
        "is_stratified": True
    }
    
    out_file = output_dir / "run_metadata.jsonl"
    with open(out_file, "a") as f:
        f.write(json.dumps(metadata) + "\n")


# ─── Optuna tuning ────────────────────────────────────────────────────────────

def optuna_tune_subject(cfg: NotebookConfig, subject_key: str, split_bundle, output_dir: Path | None = None):
    if not cfg.enable_tuning:
        return None
    if cfg.tune_subjects is not None and subject_key not in set(cfg.tune_subjects):
        return None
    if not OPTUNA_AVAILABLE:
        msg = "Optuna not available; using defaults."
        if cfg.tune_fail_fast:
            raise RuntimeError(msg)
        print(f"WARNING: {msg}")
        return None

    print_tuning_start(subject_key)
    tune_epochs = max(1, min(int(cfg.tune_max_epochs), int(cfg.epochs)))
    device = get_device()

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True),
            "dropout":        trial.suggest_float("dropout", 0.15, 0.6),
            "weight_decay":   trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        }
        cfg_t = NotebookConfig(**{**cfg.__dict__, "epochs": tune_epochs,
                                  "dropout": params["dropout"]})
        print(f"\n" + "="*70 + f"\n[Trial {trial.number}] Iniciando\n" + "="*70)
        m, crit, opt, sched = build_training_objects(cfg_t, split_bundle["class_weights_t"], params, device)
        result = train_model(cfg_t, m, split_bundle["train_loader"], split_bundle["val_loader"],
                              opt, sched, crit, device, verbose=True)
        val_f1 = float(result["best_f1"])
        print(f"[Trial {trial.number}] Finalizado: Val F1 = {val_f1:.4f}")
        trial.report(val_f1, step=0)

        # 🚀 CRITICAL: VRAM Cleanup between trials
        del m, crit, opt, sched, result
        torch.cuda.empty_cache()

        return val_f1

    # SQLite storage for interactive analysis (optuna-dashboard)
    db_path = output_dir / "optuna_study.db" if output_dir else None
    storage = f"sqlite:///{db_path}" if db_path else None

    study = optuna.create_study(
        study_name=f"tune_{subject_key}_{cfg.run_tag}",
        direction="maximize",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg.seed),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=8),
    )
    study.optimize(objective, n_trials=int(cfg.n_trials), show_progress_bar=True)

    # Save full history to JSON
    if output_dir:
        history_file = output_dir / "optuna_history.json"
        trials_data = []
        for t in study.trials:
            trials_data.append({
                "number": t.number, "value": t.value,
                "params": t.params, "state": str(t.state)
            })
        history_file.write_text(json.dumps(trials_data, indent=2))
        print(f"Full Optuna history saved to: {history_file}")

    best_params = {k: float(study.best_params[k]) for k in ("learning_rate", "dropout", "weight_decay")}
    print_tuning_result(subject_key, study.best_value, best_params)
    return best_params


# ─── Run all subjects (batch mode) ────────────────────────────────────────────

def run_all_subjects(
    cfg: NotebookConfig,
    run_subjects: List[Dict],
    tuned_params_out: bool = True,
    checkpoint_every: int = 5,
    mode_name: str = "per_subject",
):
    device = get_device()
    output_dir = build_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    print_subjects_list(run_subjects)

    default_params = {"learning_rate": float(cfg.learning_rate),
                      "dropout": float(cfg.dropout),
                      "weight_decay": float(cfg.weight_decay)}
    global_params = dict(default_params)
    param_source = "default"

    if cfg.enable_tuning:
        ref = next((r for r in run_subjects if r["subject_id"] == cfg.tuning_subject_id), None)
        if ref is None:
            raise RuntimeError(f"Tuning subject {cfg.tuning_subject_id} not found.")
        # Move to GPU for tuning
        data_t_tune = torch.as_tensor(ref["data"]).to(device=device, dtype=torch.float32)
        labels_t_tune = torch.as_tensor(ref["labels"]).to(device=device, dtype=torch.long).squeeze()
        bundle_tune = prepare_split_and_loaders(cfg, data_t_tune, labels_t_tune)
        try:
            tuned = optuna_tune_subject(cfg, cfg.tuning_subject_id, bundle_tune, output_dir=output_dir)
            if tuned:
                global_params.update(tuned)
                # Apply to cfg immediately so subsequent subject runs use it for model building
                cfg.dropout = global_params["dropout"]
                param_source = f"tuned_from_{cfg.tuning_subject_id}"
        except Exception as exc:
            if cfg.tune_fail_fast:
                raise
            print(f"WARNING: tuning failed ({exc}); using defaults.")

    if tuned_params_out:
        out_file = output_dir / f"best_params_{cfg.tuning_subject_id}.json"
        out_file.write_text(json.dumps({
            "schema_version": cfg.schema_version, "model_name": cfg.model_name,
            "run_tag": cfg.run_tag, "tuning_subject_id": cfg.tuning_subject_id,
            "param_source": param_source, "params": global_params,
        }, indent=2))
        print_param_source(out_file, param_source)

    run_results: List[Dict] = []

    for idx, item in enumerate(run_subjects, start=1):
        sid, sr = item["subject_id"], item["sampling_rate"]
        data = item["data"]
        # Ensure data is Tensor (Boundary is in main.py, but this makes it robust)
        data_t = torch.as_tensor(data).to(device=device, dtype=torch.float32)
        labels_t = torch.as_tensor(item["labels"]).to(device=device, dtype=torch.long).squeeze()
        
        if len(torch.unique(labels_t)) < cfg.num_classes:
            msg = f"Skipping {sid}: missing classes"
            if cfg.continue_on_error:
                print(f"WARNING: {msg}")
                run_results.append({"subject_id": sid, "sampling_rate": sr,
                                    "status": "failed_missing_classes", "error": msg})
                continue
            raise RuntimeError(msg)

        print_subject_start(idx, len(run_subjects), sid)
        set_seed(cfg.seed)
        bundle = prepare_split_and_loaders(cfg, data_t, labels_t)
        model, criterion, optimizer, scheduler = build_training_objects(
            cfg, bundle["class_weights_t"], global_params, device)

        result = train_model(cfg, model, bundle["train_loader"], bundle["val_loader"],
                             optimizer, scheduler, criterion, device,
                             verbose=True, output_dir=output_dir, checkpoint_every=checkpoint_every)

        y_true, y_pred, y_probs = evaluate_test_split(model, bundle["test_loader"], device)
        save_confusion_matrix_epoch(cfg, y_true, y_pred, list(cfg.class_order),
                                    result["best_epoch"], suffix="test")

        rec = {
            "subject_id": sid, "sampling_rate": int(sr), "status": "success",
            "param_source": param_source, "hyperparams": global_params,
            "tuned_params": global_params if "tuned_from" in param_source else None,
            "mat_path": item.get("mat_path", ""), "history": result["history"],
            "best_state": result["best_state"], "best_epoch": int(result["best_epoch"]),
            "best_acc": float(result["best_acc"]), "best_f1": float(result["best_f1"]),
            "runtime_sec": float(result["runtime_sec"]), "stopped_early": bool(result["stopped_early"]),
            "y_true": y_true, "y_pred": y_pred, "y_probs": y_probs,
            "n_train": len(bundle["train_loader"].dataset), "n_val": len(bundle["val_loader"].dataset),
            "n_test": len(bundle["test_loader"].dataset), "class_weights": bundle["class_weights_t"].tolist(),
            "split_seed": int(cfg.seed),
        }
        run_results.append(rec)
        save_run_metadata(cfg, rec, mode_name, output_dir)

    plot_ranked_accuracy(cfg, run_results, title="Accuracy Ranking - All Subjects")
    return run_results, global_params, param_source, output_dir


# ─── Mixed-subject training ───────────────────────────────────────────────────

def train_mixed(
    cfg: NotebookConfig,
    run_subjects: List[Dict],
    device: torch.device | None = None,
    debug: bool = False,
    test_external: Tuple[np.ndarray, np.ndarray, str] | None = None,
    mode_name: str = "mixed",
):
    device = device or get_device()
    output_dir = build_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Subject-wise Holdout (10% global test) ---
    train_pool_X, train_pool_y = [], []
    subject_holdouts = {}

    print(f"Preparing mixed-subject datasets with {cfg.test_size*100:.0f}% holdout per subject.")
    
    current_offset = 0
    for subj in run_subjects:
        sid = subj["subject_id"]
        # Compute local holdout indices (stratified 10%)
        _, h_idx_local = compute_stratified_indices(subj["labels"], test_size=cfg.test_size, seed=cfg.seed)
        
        # Store global indices for zero-copy evaluation later
        subject_holdouts[sid] = h_idx_local + current_offset
        
        # Keep data/labels in the list for concatenation
        train_pool_X.append(subj["data"])
        train_pool_y.append(subj["labels"])
        current_offset += len(subj["labels"])

    # Stage 1: Create Global Pool
    X_pool = torch.cat(train_pool_X, dim=0)
    y_pool = torch.cat(train_pool_y, dim=0)
    # IMMEDIATELY delete individual subjects list to free VRAM
    del train_pool_X, train_pool_y
    torch.cuda.empty_cache()

    # Stage 2: Create Global Holdout (Test Interno) via Indices
    tv_idx, holdout_idx = compute_stratified_indices(y_pool, test_size=cfg.test_size, seed=cfg.seed)
    
    # We copy only the holdout (10%) to return in subject_holdouts if needed, 
    # but the mixed mode usually wants one global bundle.
    # To keep it simple and ultra-safe, we just use the global pool.
    
    # Stage 3: Prepare loaders using the global pool and the tv_idx
    bundle = prepare_split_and_loaders(cfg, X_pool, y_pool, initial_indices=tv_idx)
    num_mixed_trials = len(bundle['train_loader'].dataset) + len(bundle['val_loader'].dataset) + len(bundle['test_loader'].dataset)
    
    # We can't del X_pool yet because loaders use it, but we can del  the indices
    del tv_idx
    # Remove local references (loaders in bundle keep them alive in VRAM)
    del X_pool, y_pool
    torch.cuda.empty_cache()
    
    params = {"learning_rate": float(cfg.learning_rate),
               "dropout": float(cfg.dropout), "weight_decay": float(cfg.weight_decay)}
    
    if cfg.enable_tuning:
        tuned = optuna_tune_subject(cfg, "MIXED_POOL", bundle, output_dir=output_dir)
        if tuned:
            params.update(tuned)
            # CRITICAL: Apply to cfg so build_training_objects uses the tuned dropout
            cfg.dropout = params["dropout"]
            print(f"Using tuned params for MIXED_POOL: {params}")
            
            # Persist to .env automatically
            from .eeg_transformer_config import update_env_with_tuned_params
            update_env_with_tuned_params(params)
            print("Updated .env with best params for MIXED_POOL.")

    model, criterion, optimizer, scheduler = build_training_objects(
        cfg, bundle["class_weights_t"], params, device)

    print(f"Running mixed-subject training on {num_mixed_trials} trials.")
    result = train_model(cfg, model, bundle["train_loader"], bundle["val_loader"],
                         optimizer, scheduler, criterion, device,
                         verbose=True, output_dir=output_dir, checkpoint_every=5, debug=debug)

    best_epoch = result["best_epoch"]
    last_epoch = result.get("last_epoch", best_epoch)

    # Final evaluation on mixed splits (from the 90% pool)
    y_tr_true, y_tr_pred, _ = evaluate_test_split(model, bundle["train_loader"], device)
    y_vl_true, y_vl_pred, _ = evaluate_test_split(model, bundle["val_loader"], device)
    y_ts_true, y_ts_pred, y_probs = evaluate_test_split(model, bundle["test_loader"], device)

    train_acc = torch_accuracy_score(y_tr_true, y_tr_pred)
    train_f1  = torch_f1_score(y_tr_true, y_tr_pred, num_classes=3)
    val_acc   = torch_accuracy_score(y_vl_true, y_vl_pred)
    val_f1    = torch_f1_score(y_vl_true, y_vl_pred, num_classes=3)
    test_acc  = torch_accuracy_score(y_ts_true, y_ts_pred)
    test_f1   = torch_f1_score(y_ts_true, y_ts_pred, num_classes=3)

    cm_train = save_confusion_matrix_epoch(cfg, y_tr_true, y_tr_pred, list(cfg.class_order), best_epoch, suffix="train")
    cm_val   = save_confusion_matrix_epoch(cfg, y_vl_true, y_vl_pred, list(cfg.class_order), best_epoch, suffix="val")
    cm_test  = save_confusion_matrix_epoch(cfg, y_ts_true, y_ts_pred, list(cfg.class_order), best_epoch, suffix="test")

    # --- 3. Per-subject ranking (using the 10% HOLDOUT) ---
    print_subject_ranking_header(cfg.model_name)
    print(f"Note: Ranking accuracies are calculated on the {cfg.test_size*100:.0f}% reserved holdout per subject.")
    
    ranked = []
    # Prepare a global eval dataset for zero-copy ranking
    # We need to recreate the pool as a Tensor for _eval_subject (or use the loaders' dataset)
    # Since X_pool was deleted, we use the property that the bundle's dataset still holds the reference.
    # Actually, it's easier to just use Subset on the bundle's eval_ds.
    eval_ds_global = bundle["val_loader"].dataset.dataset # The underlying EEGDataset
    
    ranked = []
    for sid, h_idx_global in subject_holdouts.items():
        # Subset is zero-copy
        h_set = torch.utils.data.Subset(eval_ds_global, h_idx_global)
        h_loader = torch.utils.data.DataLoader(h_set, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
        
        y_true_h, y_pred_h, _ = evaluate_test_split(model, h_loader, device)
        acc = torch_accuracy_score(y_true_h, y_pred_h)
        ranked.append({"subject_id": sid, "best_acc": acc})

    # Save mixed global metadata
    mixed_record = {
        "subject_id": "mixed_full",
        "n_train": len(bundle["train_loader"].dataset),
        "n_val": len(bundle["val_loader"].dataset),
        "n_test": len(bundle["test_loader"].dataset),
        "y_true": y_ts_true,
        "y_pred": y_ts_pred,
        "best_epoch": int(result["best_epoch"]),
        "stopped_early": bool(result["stopped_early"]),
        "runtime_sec": float(result["runtime_sec"]),
        "param_source": "tuned" if cfg.enable_tuning else "default",
        "status": "success",
    }
    save_run_metadata(cfg, mixed_record, mode_name, output_dir)

    if test_external is not None:
        X_ext_raw, y_ext_raw, ext_sid = test_external
        X_ext_t = torch.as_tensor(X_ext_raw).to(device=device, dtype=torch.float32)
        y_ext_t = torch.as_tensor(y_ext_raw).to(device=device, dtype=torch.long).squeeze()
        
        _, X_ext_h_idx = compute_stratified_indices(
            y_ext_t, test_size=cfg.test_size, seed=cfg.seed
        )
        # 10% separate copy for external unseen is fine (small)
        X_ext_h, y_ext_h = X_ext_t[X_ext_h_idx], y_ext_t[X_ext_h_idx]
        
        ext_acc, _, _ = _eval_subject(model, X_ext_h, y_ext_h, cfg, device)
        ranked.append({"subject_id": f"{ext_sid} (UNSEEN)", "best_acc": ext_acc})

    # plot_ranked_accuracy agora usa o novo estilo horizontal
    plot_ranked_accuracy(cfg, ranked, title="Classification Accuracy by Subject")

    # Console summary
    print_mixed_final_eval(best_epoch, last_epoch,
                           train_acc, train_f1, val_acc, val_f1, test_acc, test_f1,
                           cm_train, cm_val, cm_test)

    if test_external is not None:
        X_ext, y_ext, ext_sid = test_external
        X_ext_t = torch.as_tensor(X_ext).to(device=device, dtype=torch.float32)
        y_ext_t = torch.as_tensor(y_ext).to(device=device, dtype=torch.long).squeeze()
        
        # Avaliação final do externo no console (usando tudo RAW)
        ext_loader = DataLoader(TensorDataset(X_ext_t, y_ext_t),
                                batch_size=cfg.batch_size, shuffle=False, num_workers=0)
        y_ext_true, y_ext_pred, _ = evaluate_test_split(model, ext_loader, device)
        ext_acc_full = torch_accuracy_score(y_ext_true, y_ext_pred)
        ext_f1_full  = torch_f1_score(y_ext_true, y_ext_pred, num_classes=3)
        
        cm_ext = save_confusion_matrix_epoch(
            cfg, y_ext_true, y_ext_pred, 
            list(cfg.class_order), best_epoch, suffix=f"FINAL_REAL_TEST_{ext_sid}"
        )
        print_external_test(ext_sid, ext_acc_full, ext_f1_full, cm_ext)

    write_live_metrics(output_dir, {
        "epoch": best_epoch, "last_epoch": last_epoch,
        "best_f1": result["best_f1"], "best_acc": result["best_acc"],
        "train_acc": train_acc, "val_acc": val_acc, "test_acc": test_acc,
        "train_f1": train_f1, "val_f1": val_f1, "test_f1": test_f1,
        "fig_confusion_matrix": str(cm_test), "fig_confusion_matrix_test": str(cm_test),
    })

    return {
        "history": result["history"], "best_epoch": best_epoch,
        "best_acc": result["best_acc"], "best_f1": result["best_f1"],
        "train_acc": train_acc, "train_f1": train_f1,
        "val_acc": val_acc, "val_f1": val_f1,
        "test_acc": test_acc, "test_f1": test_f1,
        "y_true": y_ts_true, "y_pred": y_ts_pred, "y_probs": y_probs,
        "output_dir": output_dir,
    }


__all__ = [
    "set_seed", "get_device", "prepare_split_and_loaders",
    "build_training_objects", "train_model", "evaluate_test_split",
    "optuna_tune_subject", "run_all_subjects", "build_run_subjects_from_loaded",
    "train_mixed", "train_leave_k_subjects_out_cv",
]


# ─── Leave-K-Subjects-Out Cross-Validation ────────────────────────────────────

def train_leave_k_subjects_out_cv(
    cfg: NotebookConfig,
    run_subjects: List[Dict],
    mode_name: str = "cv_lkso",
):
    """
    Leave-K-Subjects-Out Cross-Validation.

    Splits subjects into N/K folds.  For each fold, K subjects are held out
    as the unseen test set; the remaining subjects form the training pool
    (split further into train/val using the same stratified logic).

    Returns a summary with per-fold and aggregate (mean±std) metrics.
    """
    import itertools

    device = get_device()
    output_dir = build_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    k = int(getattr(cfg, "cv_k_subjects", 5))
    subject_ids = [s["subject_id"] for s in run_subjects]
    n_subjects = len(subject_ids)

    # Deterministic shuffled order
    torch.manual_seed(cfg.seed)
    perm = torch.randperm(n_subjects).tolist()

    # Build folds (each is a list of subject indices)
    folds = [[] for _ in range(max(1, n_subjects // k))]
    for i, p in enumerate(perm):
        folds[i % len(folds)].append(p)

    n_folds = len(folds)
    print(f"\n{'='*70}")
    print(f"Leave-{k}-Subjects-Out CV: {n_folds} folds, {n_subjects} subjects")
    print(f"{'='*70}\n")

    fold_results = []
    params = {
        "learning_rate": float(cfg.learning_rate),
        "dropout": float(cfg.dropout),
        "weight_decay": float(cfg.weight_decay),
    }

    for fold_idx, holdout_indices in enumerate(folds):
        holdout_sids = [subject_ids[i] for i in holdout_indices]
        train_indices = [i for i in range(n_subjects) if i not in holdout_indices]

        print(f"\n{'─'*70}")
        print(f"Fold {fold_idx+1}/{n_folds}")
        print(f"  Holdout subjects: {holdout_sids}")
        print(f"  Training subjects: {[subject_ids[i] for i in train_indices]}")
        print(f"{'─'*70}")

        # Concatenate training subjects
        train_data_parts = [torch.as_tensor(run_subjects[i]["data"]).to(device=device, dtype=torch.float32)
                            for i in train_indices]
        train_label_parts = [torch.as_tensor(run_subjects[i]["labels"]).to(device=device, dtype=torch.long).squeeze()
                             for i in train_indices]
        X_train = torch.cat(train_data_parts, dim=0)
        y_train = torch.cat(train_label_parts, dim=0)
        del train_data_parts, train_label_parts

        # Bundle: train/val split from training pool (no test — holdout is the test)
        bundle = prepare_split_and_loaders(cfg, X_train, y_train)
        del X_train, y_train
        torch.cuda.empty_cache()

        set_seed(cfg.seed + fold_idx)
        model, criterion, optimizer, scheduler = build_training_objects(
            cfg, bundle["class_weights_t"], params, device)

        result = train_model(
            cfg, model, bundle["train_loader"], bundle["val_loader"],
            optimizer, scheduler, criterion, device,
            verbose=True, output_dir=output_dir, checkpoint_every=5,
        )

        # Evaluate on each holdout subject
        fold_f1s, fold_accs = [], []
        for hi in holdout_indices:
            subj = run_subjects[hi]
            acc, y_true_h, y_pred_h = _eval_subject(
                model,
                torch.as_tensor(subj["data"]).to(device=device, dtype=torch.float32),
                torch.as_tensor(subj["labels"]).to(device=device, dtype=torch.long).squeeze(),
                cfg, device,
            )
            f1 = torch_f1_score(y_true_h, y_pred_h, num_classes=cfg.num_classes)
            fold_f1s.append(f1)
            fold_accs.append(acc)
            print(f"  {subj['subject_id']}: acc={acc:.4f}, f1={f1:.4f}")

        mean_f1 = sum(fold_f1s) / len(fold_f1s)
        mean_acc = sum(fold_accs) / len(fold_accs)
        fold_results.append({
            "fold": fold_idx + 1,
            "holdout_subjects": holdout_sids,
            "val_f1": float(result["best_f1"]),
            "holdout_acc": mean_acc,
            "holdout_f1": mean_f1,
            "best_epoch": result["best_epoch"],
        })
        print(f"  Fold {fold_idx+1} mean holdout: acc={mean_acc:.4f}, f1={mean_f1:.4f}")

        # Cleanup
        del model, criterion, optimizer, scheduler, bundle
        torch.cuda.empty_cache()

    # Aggregate
    all_f1s = [r["holdout_f1"] for r in fold_results]
    all_accs = [r["holdout_acc"] for r in fold_results]
    mean_f1 = sum(all_f1s) / len(all_f1s)
    std_f1 = (sum((x - mean_f1) ** 2 for x in all_f1s) / len(all_f1s)) ** 0.5
    mean_acc = sum(all_accs) / len(all_accs)
    std_acc = (sum((x - mean_acc) ** 2 for x in all_accs) / len(all_accs)) ** 0.5

    print(f"\n{'='*70}")
    print(f"CV SUMMARY ({n_folds} folds)")
    print(f"  Holdout F1:  {mean_f1:.4f} ± {std_f1:.4f}")
    print(f"  Holdout Acc: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"{'='*70}\n")

    # Save CV results
    cv_file = output_dir / "cv_results.json"
    cv_file.write_text(json.dumps({
        "n_folds": n_folds, "k_subjects": k,
        "mean_f1": mean_f1, "std_f1": std_f1,
        "mean_acc": mean_acc, "std_acc": std_acc,
        "folds": fold_results,
    }, indent=2))
    print(f"CV results saved to: {cv_file}")

    return fold_results, {"mean_f1": mean_f1, "std_f1": std_f1,
                          "mean_acc": mean_acc, "std_acc": std_acc}
