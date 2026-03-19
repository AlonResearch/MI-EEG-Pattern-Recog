from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
import contextlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from .eeg_transformer_config import NotebookConfig, build_output_dir, build_models_dir
from .eeg_transformer_data import build_run_subjects_from_loaded
from .eeg_transformer_dataset import EEGDataset
from .eeg_transformer_model import build_model_from_config
from .checkpointing import save_checkpoint, load_last_checkpoint
from .eeg_transformer_reports import (
    save_confusion_matrix_epoch,
    save_training_curves_epoch,
)
from .live_metrics_store import write_live_metrics
 
# Color constants for better logging visibility
CLR_RST = "\033[0m"
CLR_BND = "\033[1m"
CLR_GRN = "\033[92m"
CLR_YLW = "\033[93m"
CLR_BLU = "\033[94m"
CLR_CYN = "\033[96m"
CLR_MAG = "\033[95m"

try:
    import transformer_engine.pytorch as te
    from transformer_engine.pytorch.optimizers import FusedAdam as TEFusedAdam
    from transformer_engine.common.recipe import Format, DelayedScaling
    TE_AVAILABLE = True
except Exception as e:
    import sys
    # Se falhar o import específico, tentamos o genérico pra não quebrar tudo
    try:
        import transformer_engine.pytorch as te
        TEFusedAdam = None
        from transformer_engine.common.recipe import Format, DelayedScaling
        TE_AVAILABLE = True
    except Exception:
        import traceback
        print("[FP8] Transformer Engine import failed (FP8 disabled):", file=sys.stderr)
        # traceback.print_exc(file=sys.stderr)
        te = None
        TEFusedAdam = None
        Format = DelayedScaling = None  # type: ignore[assignment]
        TE_AVAILABLE = False

try:
    import optuna

    OPTUNA_AVAILABLE = True
except Exception:  # noqa: BLE001
    optuna = None
    OPTUNA_AVAILABLE = False


def build_fp8_recipe(cfg: NotebookConfig) -> DelayedScaling:
    fmt = cfg.fp8_format.upper()
    if fmt == "E4M3":
        fp8_format = Format.E4M3
    elif fmt == "E5M2":
        fp8_format = Format.E5M2
    else:
        fp8_format = Format.HYBRID
    return DelayedScaling(
        fp8_format=fp8_format,
        amax_history_len=cfg.fp8_amax_history_len,
        amax_compute_algo="max",
        margin=2.0,  # 2.0 é o padrão seguro para evitar underflows e overflows simultâneos
    )


def set_seed(seed: int = 42) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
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


def run_epoch(
    cfg: NotebookConfig,
    model,
    loader,
    optimizer,
    criterion,
    device,
    clip_norm: float,
    train: bool = True,
    use_fp8: bool = False,
    use_amp: bool = False,
    debug: bool = False,
    global_step: int = 0,
    warmup_steps: int = 100,
):
    model.train(train)
    total_loss = 0.0
    all_labels_tensors: List[torch.Tensor] = []
    all_preds_tensors: List[torch.Tensor] = []

    # FP8 ativo apenas no treino para evitar restrições de dimensão na validação
    fp8_enabled = train and use_fp8 and TE_AVAILABLE and device.type == "cuda"
    fp8_recipe = build_fp8_recipe(cfg) if fp8_enabled else None
    amp_enabled = use_amp and device.type == "cuda" and train

    total_steps = len(loader)
    with torch.set_grad_enabled(train):
        step = 0
        running_loss = 0.0
        running_correct = 0.0
        running_count = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            # Check defensivo: se o input tiver NaNs, não adianta treinar
            if torch.isnan(x).any():
                print(f"{CLR_YLW}\n[WARNING] NaN in input data at step {step+1}, skipping batch.{CLR_RST}")
                step += 1
                continue
            
            # Trunca x se estiver maior que cfg.length
            if x.size(2) > cfg.length:
                x = x[:, :, :cfg.length]

            if train:
                optimizer.zero_grad()
                # Warmup Linear: ajuda estabilidade FP8 e gradientes iniciais
                current_total_step = global_step + step
                if warmup_steps > 0 and current_total_step < warmup_steps:
                    lr_scale = min(1.0, float(current_total_step + 1) / float(warmup_steps))
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_scale * float(cfg.learning_rate)

            if fp8_enabled:
                with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe):
                    if amp_enabled:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            logits = model(x)
                    else:
                        logits = model(x)
                
                # Cálculo da Loss fora do autocast FP8 para precisão total ("precissão no loss")
                loss = criterion(logits.float(), y)

                if train:
                    # Backward deve estar dentro do autocast FP8 para usar amax/scaling do TE
                    with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe):
                        loss.backward()
            else:
                if amp_enabled:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = model(x)
                        loss = criterion(logits, y)
                else:
                    logits = model(x)
                    loss = criterion(logits, y)

                if train:
                    loss.backward()

            if train:
                # Safety Guard: Check for NaNs before optimizer step
                has_nan = torch.isnan(loss).any()
                if not has_nan:
                    for p in model.parameters():
                        if p.grad is not None and torch.isnan(p.grad).any():
                            has_nan = True
                            break
                
                if not has_nan:
                    nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                    optimizer.step()
                else:
                    # Soft skip: não atualiza pesos, mas registra aviso e segue o loop
                    print(f"{CLR_YLW}\n[WARNING] NaN detected at step {step+1}, skipping weights update.{CLR_RST}")
                    optimizer.zero_grad()
            batch_loss = loss.item()
            total_loss += batch_loss
            preds = torch.argmax(logits, dim=1)
            batch_acc = (preds == y).float().mean().item()

            # acumuladores para médias em janela inteira até aqui
            running_loss += batch_loss * x.size(0)
            running_correct += (preds == y).float().sum().item()
            running_count += x.size(0)
            all_labels_tensors.append(y.detach())
            all_preds_tensors.append(preds.detach())

            # Debug: VRAM por batch
            if debug and device.type == "cuda":
                print(
                    "[DEBUG] batch_size="
                    f"{x.size(0)}, "
                    f"cuda_allocated="
                    f"{torch.cuda.memory_allocated()/1024**3:.2f} GB, "
                    f"cuda_reserved="
                    f"{torch.cuda.memory_reserved()/1024**3:.2f} GB",
                )

            step += 1
            if debug:
                break

    y_true_t = torch.cat(all_labels_tensors)
    y_pred_t = torch.cat(all_preds_tensors)
    y_true = y_true_t.cpu().numpy()
    y_pred = y_pred_t.cpu().numpy()
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    return total_loss / max(len(loader), 1), acc, f1, y_true, y_pred


def prepare_split_and_loaders(
    cfg: NotebookConfig,
    data_np: np.ndarray,
    labels_np: np.ndarray,
    seed_offset: int,
) -> Dict:
    from sklearn.model_selection import train_test_split

    local_seed = int(cfg.seed + seed_offset)
    X_train_val, X_test_local, y_train_val, y_test_local = train_test_split(
        data_np,
        labels_np,
        test_size=cfg.test_size,
        random_state=local_seed,
        stratify=labels_np,
    )

    val_relative = cfg.val_size / (1.0 - cfg.test_size)
    X_train_local, X_val_local, y_train_local, y_val_local = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_relative,
        random_state=local_seed,
        stratify=y_train_val,
    )

    idx_rest_local = np.where(y_train_local == 0)[0]
    idx_elbow_local = np.where(y_train_local == 1)[0]
    idx_hand_local = np.where(y_train_local == 2)[0]

    np.random.seed(local_seed)
    np.random.shuffle(idx_rest_local)
    num_rest_local = int(len(idx_rest_local) * cfg.rest_percentage)
    sampled_rest_local = idx_rest_local[:num_rest_local]

    balanced_indices_local = np.concatenate([sampled_rest_local, idx_elbow_local, idx_hand_local])
    np.random.shuffle(balanced_indices_local)

    X_train_local = X_train_local[balanced_indices_local]
    y_train_local = y_train_local[balanced_indices_local].astype(np.int64).squeeze()
    y_val_local = y_val_local.astype(np.int64).squeeze()
    y_test_local = y_test_local.astype(np.int64).squeeze()

    mean_local = X_train_local.mean(axis=(0, 2), keepdims=True)
    std_local = X_train_local.std(axis=(0, 2), keepdims=True) + 1e-8
    X_train_local = ((X_train_local - mean_local) / std_local).astype(np.float32)
    X_val_local = ((X_val_local - mean_local) / std_local).astype(np.float32)
    X_test_local = ((X_test_local - mean_local) / std_local).astype(np.float32)

    train_counts_local = np.bincount(y_train_local, minlength=cfg.num_classes).astype(np.float32)
    class_weights_local = train_counts_local.sum() / (
        cfg.num_classes * np.maximum(train_counts_local, 1.0)
    )
    device = get_device()
    class_weights_t_local = torch.tensor(
        class_weights_local,
        dtype=torch.float32,
        device=device,
    )

    # Estratégia All-in-VRAM para o split de treino: joga todo o X_train/y_train para a GPU de uma vez
    if device.type == "cuda":
        X_train_t = torch.tensor(X_train_local, dtype=torch.float32, device=device)
        y_train_t = torch.tensor(y_train_local, dtype=torch.long, device=device)
        train_dataset_local = TensorDataset(X_train_t, y_train_t)

        # Para dados que já moram na GPU, DataLoader deve ser mono-thread e sem pin_memory
        train_loader_local = DataLoader(
            train_dataset_local,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            pin_memory=False,
        )
    else:
        # Fallback CPU: usa o EEGDataset original
        train_dataset_local = EEGDataset(X_train_local, y_train_local, augment=True)
        num_workers = getattr(cfg, "num_workers", 0)
        pin_memory = torch.cuda.is_available() and getattr(cfg, "pin_memory", True)
        train_loader_local = DataLoader(
            train_dataset_local,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    # Validação e teste continuam em CPU com EEGDataset (movidos para device dentro de run_epoch/evaluate)
    val_dataset_local = EEGDataset(X_val_local, y_val_local, augment=False)
    test_dataset_local = EEGDataset(X_test_local, y_test_local, augment=False)

    num_workers_eval = getattr(cfg, "num_workers", 0)
    pin_memory_eval = torch.cuda.is_available() and getattr(cfg, "pin_memory", True)

    # Na validação desativamos drop_last para não dar erro com sujeitos pequenos
    # Como desativamos o FP8 no run_epoch para eval, não há restrição de múltiplo de 8
    drop_last_eval = False 

    val_loader_local = DataLoader(
        val_dataset_local,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=num_workers_eval,
        pin_memory=pin_memory_eval,
        drop_last=drop_last_eval,
    )
    test_loader_local = DataLoader(
        test_dataset_local,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=num_workers_eval,
        pin_memory=pin_memory_eval,
        drop_last=drop_last_eval,
    )

    return {
        "X_train": X_train_local,
        "X_val": X_val_local,
        "X_test": X_test_local,
        "y_train": y_train_local,
        "y_val": y_val_local,
        "y_test": y_test_local,
        "class_weights_t": class_weights_t_local,
        "class_weights": class_weights_local,
        "train_loader": train_loader_local,
        "val_loader": val_loader_local,
        "test_loader": test_loader_local,
    }


def build_training_objects(cfg: NotebookConfig, class_weights_t, params, device):
    model_local = build_model_from_config(cfg, device)

    criterion_local = nn.CrossEntropyLoss(
        weight=class_weights_t,
        label_smoothing=cfg.label_smoothing,
    )

    # Optimizer: usa TEFusedAdam se FP8 estiver ativo, fallback para torch.optim.AdamW
    # FusedAdam(adam_w_mode=True) é o equivalente ao AdamW no Transformer Engine
    # exp_avg_dtype=torch.uint8 habilita os estados (moments) do optimizer em FP8
    use_te_optim = cfg.use_fp8 and TE_AVAILABLE and TEFusedAdam is not None and device.type == "cuda"
    if use_te_optim:
        optimizer_local = TEFusedAdam(
            model_local.parameters(),
            lr=float(params["learning_rate"]),
            weight_decay=float(params["weight_decay"]),
            adam_w_mode=True,
            exp_avg_dtype=torch.uint8,
            exp_avg_sq_dtype=torch.float32,
            eps=1e-6,
        )
    else:
        optimizer_local = torch.optim.AdamW(
            model_local.parameters(),
            lr=float(params["learning_rate"]),
            weight_decay=float(params["weight_decay"]),
            betas=(0.9, 0.999),
            eps=1e-6,
        )

    scheduler_local = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_local,
        T_max=max(int(cfg.epochs), 1),
    )

    return model_local, criterion_local, optimizer_local, scheduler_local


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
    quick_eval_loader=None,
    quick_eval_label: str | None = None,
):
    history = {
        "train_loss": [],
        "train_acc": [],
        "train_f1": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "lr": [],
    }

    best_f1_local = -1.0
    best_acc_local = -1.0
    best_state_local = None
    patience_counter = 0
    best_epoch_local = 0
    final_y_true_local = None
    final_y_pred_local = None
    stopped_early_local = False
    start_time = time.perf_counter()

    if verbose:
        print("\n" + "=" * 60)
        print("STARTING TRAINING")
        print("=" * 60 + "\n")

    use_fp8 = cfg.use_fp8 and TE_AVAILABLE and device.type == "cuda"
    if verbose:
        if use_fp8:
            print(
                "[FP8] Enabled (Transformer Engine + CUDA). "
                "Forward, backward e optimizer states (moments) em FP8.\n"
            )
        else:
            reasons = []
            if not cfg.use_fp8:
                reasons.append("USE_FP8=false in config/.env")
            elif not TE_AVAILABLE:
                reasons.append("Transformer Engine not installed (pip install transformer-engine)")
            elif device.type != "cuda":
                reasons.append(f"device is {device.type}, FP8 requires CUDA")
            print(f"[FP8] Disabled: {'; '.join(reasons)}\n")

    stopping_metric = "val_f1"
    best_val_loss = float("inf")
    global_step_counter = 0

    for epoch in range(1, int(cfg.epochs) + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc, train_f1, _, _ = run_epoch(
            loader=train_loader,
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            cfg=cfg,
            clip_norm=cfg.clip_norm,
            train=True,
            use_fp8=use_fp8,
            use_amp=False,
            debug=debug,
            global_step=global_step_counter,
            warmup_steps=100 if not debug else 20,
        )
        global_step_counter += len(train_loader)
        val_loss, val_acc, val_f1, y_true_epoch, y_pred_epoch = run_epoch(
            cfg=cfg,
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            clip_norm=cfg.clip_norm,
            train=False,
            use_fp8=use_fp8,
            debug=debug,
        )

        if debug:
            torch.cuda.empty_cache()

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_f1"].append(train_f1)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["lr"].append(current_lr)

        # Salvar confusion matrix de validação (a cada 10 ou 50 epochs conforme total; evita lotar disco)
        cm_interval = 50 if cfg.epochs >= 100 else 10
        if output_dir is not None and not debug and (epoch % cm_interval == 0 or epoch == 1):
            save_confusion_matrix_epoch(
                cfg,
                y_true_epoch,
                y_pred_epoch,
                list(cfg.class_order),
                epoch,
                suffix="val",
                save_npz=False,
            )

        if val_f1 - best_f1_local > cfg.early_stop_min_delta:
            best_f1_local = val_f1
            best_acc_local = val_acc
            best_state_local = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            best_epoch_local = epoch
            final_y_true_local, final_y_pred_local = y_true_epoch, y_pred_epoch
            marker = "  Best!"
        else:
            patience_counter += 1
            marker = ""

        if verbose:
            print(
                f" {CLR_BND}Epoch {epoch:03d}/{cfg.epochs}{CLR_RST} | "
                f"{CLR_YLW}Train_Loss: {train_loss:.4f}{CLR_RST} {CLR_GRN}Acc_Train: {train_acc:.3f}{CLR_RST} | "
                f"{CLR_MAG}Acc_Validation: {val_acc:.3f} F1_Validation: {val_f1:.3f}{CLR_RST} | "
                f"LR: {current_lr:.2e}{marker}"
            )

        # Avaliação rápida no test set (a cada epoch; test set só usado para avaliação, nunca treino)
        if quick_eval_loader is not None:
            y_true_q, y_pred_q, _ = evaluate_test_split(
                model,
                test_loader_local=quick_eval_loader,
                device=device,
            )
            acc_q = accuracy_score(y_true_q, y_pred_q)
            f1_q = f1_score(y_true_q, y_pred_q, average="macro")
            if verbose:
                print(
                    f" {CLR_CYN}>> Test (10% holdout): Acc_Test: {acc_q:.3f} F1_Test: {f1_q:.3f}{CLR_RST}"
                )

        if (
            checkpoint_every > 0
            and output_dir is not None
            and (epoch % checkpoint_every == 0 or marker)
        ):
            metrics_payload = {
                "epoch": epoch,
                "best_f1": best_f1_local,
                "best_acc": best_acc_local,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "train_acc": float(train_acc),
                "val_acc": float(val_acc),
                "train_f1": float(train_f1),
                "val_f1": float(val_f1),
            }
            save_checkpoint(
                output_dir,
                epoch,
                model,
                optimizer,
                history,
                metrics_payload,
            )
            curves_path = save_training_curves_epoch(cfg, history, epoch)
            metrics_payload["fig_training_curves"] = str(curves_path)
            write_live_metrics(output_dir, metrics_payload)
        elif output_dir is not None:
            # Always keep live_metrics.json updated at least once per epoch
            metrics_payload = {
                "epoch": epoch,
                "best_f1": best_f1_local,
                "best_acc": best_acc_local,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "train_acc": float(train_acc),
                "val_acc": float(val_acc),
                "train_f1": float(train_f1),
                "val_f1": float(val_f1),
            }
            write_live_metrics(output_dir, metrics_payload)

        # Salvar modelo compacto a cada N épocas (sobrescrevendo o anterior)
        if cfg.save_model_every > 0:
            if epoch % cfg.save_model_every == 0 or epoch == cfg.epochs:
                models_dir = build_models_dir(cfg)
                models_dir.mkdir(parents=True, exist_ok=True)
                ckpt_path = models_dir / "eeg_transformer_last.pth"
                torch.save(model.state_dict(), ckpt_path)

        if debug:
            # No modo debug, não fazemos early stopping normal; saímos após 1 época.
            break

        if patience_counter >= cfg.early_stop_patience:
            stopped_early_local = True
            if verbose:
                print(f"\nEarly stopping triggered at epoch {epoch}")
            break

    if best_state_local is not None:
        model.load_state_dict(best_state_local)
        model.to(device)

    runtime_sec_local = float(time.perf_counter() - start_time)

    history["test_loss"] = history["val_loss"]
    history["test_acc"] = history["val_acc"]
    history["test_f1"] = history["val_f1"]

    last_epoch_local = len(history["train_loss"])

    if verbose:
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"Last Epoch:  {last_epoch_local} (treino rodou até aqui)")
        print(f"Best Epoch:  {best_epoch_local} (melhor Val F1, modelo restaurado)")
        print(f"Best Val Accuracy: {best_acc_local:.4f}")
        print(f"Best Val F1-Score: {best_f1_local:.4f}")
        print(f"Runtime (sec): {runtime_sec_local:.2f}")
        print("=" * 60)

    return {
        "history": history,
        "best_state": best_state_local,
        "best_epoch": best_epoch_local,
        "last_epoch": last_epoch_local,
        "best_acc": best_acc_local,
        "best_f1": best_f1_local,
        "final_y_true": final_y_true_local,
        "final_y_pred": final_y_pred_local,
        "runtime_sec": runtime_sec_local,
        "stopped_early": stopped_early_local,
    }


def evaluate_test_split(model, test_loader_local, device):
    model.eval()
    labels_local: List[np.ndarray] = []
    preds_local: List[np.ndarray] = []
    probs_local: List[np.ndarray] = []
    with torch.no_grad():
        for x, y in test_loader_local:
            x = x.to(device)
            logits = model(x)
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            labels_local.append(y.cpu().numpy())
            preds_local.append(preds.cpu().numpy())
            probs_local.append(probs.cpu().numpy())

    return (
        np.concatenate(labels_local),
        np.concatenate(preds_local),
        np.concatenate(probs_local),
    )


def optuna_tune_subject(cfg: NotebookConfig, subject_key: str, split_bundle):
    if not cfg.enable_tuning:
        return None
    if cfg.tune_subjects is not None and subject_key not in set(cfg.tune_subjects):
        return None
    if not OPTUNA_AVAILABLE:
        msg = "Optuna is not available; proceeding with default hyperparameters."
        if cfg.tune_fail_fast:
            raise RuntimeError(msg)
        print(f"WARNING: {msg}")
        return None

    print(f"\nTuning hyperparameters for {subject_key} with {cfg.n_trials} trial(s)...")
    tune_epochs = max(1, min(int(cfg.tune_max_epochs), int(cfg.epochs)))
    device = get_device()

    def objective(trial):
        params_trial = {
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True),
            "dropout": trial.suggest_float("dropout", 0.15, 0.6),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "context_length": trial.suggest_int("context_length", 400, 800, step=100),
        }
        cfg_local = NotebookConfig(
            **{
                **cfg.__dict__,
                "epochs": tune_epochs,
                "dropout": params_trial["dropout"],
                "length": params_trial["context_length"],
            }
        )
        model_t, criterion_t, optimizer_t, scheduler_t = build_training_objects(
            cfg_local,
            class_weights_t=split_bundle["class_weights_t"],
            params=params_trial,
            device=device,
        )

        result_t = train_model(
            cfg_local,
            model=model_t,
            train_loader=split_bundle["train_loader"],
            val_loader=split_bundle["val_loader"],
            optimizer=optimizer_t,
            scheduler=scheduler_t,
            criterion=criterion_t,
            device=device,
            verbose=False,
        )

        val_f1 = float(result_t["best_f1"])
        trial.report(val_f1, step=0)
        return val_f1

    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=8)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=int(cfg.n_trials), show_progress_bar=True)

    best_params = {
        "learning_rate": float(study.best_params["learning_rate"]),
        "dropout": float(study.best_params["dropout"]),
        "weight_decay": float(study.best_params["weight_decay"]),
    }
    print(
        f"  Best tuning result for {subject_key}: "
        f"val_f1={study.best_value:.4f}, params={best_params}"
    )
    return best_params


def run_all_subjects(
    cfg: NotebookConfig,
    run_subjects: List[Dict],
    tuned_params_out: bool = True,
    checkpoint_every: int = 5,
):
    device = get_device()
    output_dir = build_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nRun subjects resolved: {len(run_subjects)}")
    for item in run_subjects:
        print(f"  - {item['subject_id']} ({item['sampling_rate']}Hz)")

    default_params = {
        "learning_rate": float(cfg.learning_rate),
        "dropout": float(cfg.dropout),
        "weight_decay": float(cfg.weight_decay),
    }
    global_tuned_params = dict(default_params)
    global_param_source = "default"
    tuning_subject_id = cfg.tuning_subject_id

    reference_item = next(
        (r for r in run_subjects if r["subject_id"] == tuning_subject_id),
        None,
    )
    if cfg.enable_tuning:
        if reference_item is None:
            raise RuntimeError(
                f"Requested tuning reference subject {tuning_subject_id} is not in selected files."
            )

        print(
            f"\nRunning Optuna only on {tuning_subject_id} "
            f"(global params for all subjects)..."
        )
        set_seed(cfg.seed + 1400)
        split_bundle_tune = prepare_split_and_loaders(
            cfg,
            reference_item["data"].astype(np.float32),
            reference_item["labels"].astype(np.int64).squeeze(),
            seed_offset=1400,
        )
        try:
            tuned_once = optuna_tune_subject(cfg, tuning_subject_id, split_bundle_tune)
            if tuned_once is not None:
                global_tuned_params = {
                    "learning_rate": float(tuned_once["learning_rate"]),
                    "dropout": float(tuned_once["dropout"]),
                    "weight_decay": float(tuned_once["weight_decay"]),
                }
                global_param_source = f"tuned_from_{tuning_subject_id}"
            else:
                global_param_source = "default_optuna_unavailable_or_disabled"
        except Exception as exc:  # noqa: BLE001
            if cfg.tune_fail_fast:
                raise
            print(f"WARNING: tuning failed on {tuning_subject_id}; using defaults ({exc})")
            global_tuned_params = dict(default_params)
            global_param_source = "default_tuning_failed"

    if tuned_params_out:
        tuned_params_file = output_dir / f"best_params_{tuning_subject_id}.json"
        tuning_payload = {
            "schema_version": cfg.schema_version,
            "model_name": cfg.model_name,
            "run_tag": cfg.run_tag,
            "tuning_subject_id": tuning_subject_id,
            "param_source": global_param_source,
            "params": global_tuned_params,
        }
        with tuned_params_file.open("w", encoding="utf-8") as f:
            json.dump(tuning_payload, f, indent=2)
        print(f"Saved global batch parameters: {tuned_params_file}")
        print(f"Global param source: {global_param_source}")

    run_results: List[Dict] = []

    for run_idx, run_item in enumerate(run_subjects, start=1):
        sid = run_item["subject_id"]
        sr = run_item["sampling_rate"]
        subject_data = run_item["data"].astype(np.float32)
        subject_labels = run_item["labels"].astype(np.int64).squeeze()

        if len(np.unique(subject_labels)) < cfg.num_classes:
            msg = f"Skipping {sid}: not all classes are present"
            if cfg.continue_on_error:
                print(f"WARNING: {msg}")
                run_results.append(
                    {
                        "subject_id": sid,
                        "sampling_rate": sr,
                        "status": "failed_missing_classes",
                        "error": msg,
                    }
                )
                continue
            raise RuntimeError(msg)

        print(f"\n[{run_idx}/{len(run_subjects)}] Running subject: {sid}")
        set_seed(cfg.seed + run_idx)
        split_bundle = prepare_split_and_loaders(
            cfg,
            subject_data,
            subject_labels,
            seed_offset=run_idx,
        )

        effective_params = dict(global_tuned_params)
        param_source = global_param_source
        tuned_params = (
            dict(global_tuned_params) if global_param_source.startswith("tuned_from_") else None
        )

        model_local, criterion_local, optimizer_local, scheduler_local = build_training_objects(
            cfg,
            class_weights_t=split_bundle["class_weights_t"],
            params=effective_params,
            device=device,
        )

        result_local = train_model(
            cfg,
            model=model_local,
            train_loader=split_bundle["train_loader"],
            val_loader=split_bundle["val_loader"],
            optimizer=optimizer_local,
            scheduler=scheduler_local,
            criterion=criterion_local,
            device=device,
            verbose=True,
            output_dir=output_dir,
            checkpoint_every=checkpoint_every,
        )

        y_true_local, y_pred_local, y_probs_local = evaluate_test_split(
            model=model_local,
            test_loader_local=split_bundle["test_loader"],
            device=device,
        )

        save_confusion_matrix_epoch(
            cfg,
            y_true_local,
            y_pred_local,
            list(cfg.class_order),
            result_local["best_epoch"],
            suffix="test",
        )

        run_results.append(
            {
                "subject_id": sid,
                "sampling_rate": int(sr),
                "status": "success",
                "param_source": param_source,
                "hyperparams": effective_params,
                "tuned_params": tuned_params,
                "mat_path": run_item.get("mat_path", ""),
                "history": result_local["history"],
                "best_state": result_local["best_state"],
                "best_epoch": int(result_local["best_epoch"]),
                "best_acc": float(result_local["best_acc"]),
                "best_f1": float(result_local["best_f1"]),
                "runtime_sec": float(result_local["runtime_sec"]),
                "stopped_early": bool(result_local["stopped_early"]),
                "y_true": y_true_local,
                "y_pred": y_pred_local,
                "y_probs": y_probs_local,
                "n_train": int(len(split_bundle["y_train"])),
                "n_val": int(len(split_bundle["y_val"])),
                "n_test": int(len(split_bundle["y_test"])),
                "class_weights": split_bundle["class_weights"],
                "split_seed": int(cfg.seed + run_idx),
            }
        )

    return run_results, global_tuned_params, global_param_source, output_dir


def train_mixed(
    cfg: NotebookConfig,
    X_all: np.ndarray,
    y_all: np.ndarray,
    device: torch.device | None = None,
    debug: bool = False,
):
    device = device or get_device()
    output_dir = build_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_bundle = prepare_split_and_loaders(
        cfg,
        X_all,
        y_all,
        seed_offset=0,
    )

    effective_params = {
        "learning_rate": float(cfg.learning_rate),
        "dropout": float(cfg.dropout),
        "weight_decay": float(cfg.weight_decay),
    }

    model_local, criterion_local, optimizer_local, scheduler_local = build_training_objects(
        cfg,
        class_weights_t=split_bundle["class_weights_t"],
        params=effective_params,
        device=device,
    )

    print("Running mixed-subject training on concatenated dataset.")
    result_local = train_model(
        cfg,
        model=model_local,
        train_loader=split_bundle["train_loader"],
        val_loader=split_bundle["val_loader"],
        optimizer=optimizer_local,
        scheduler=scheduler_local,
        criterion=criterion_local,
        device=device,
        verbose=True,
        output_dir=output_dir,
        checkpoint_every=5,
        quick_eval_loader=split_bundle["test_loader"],
        quick_eval_label="mixed_test",
        debug=debug,
    )

    best_epoch = result_local["best_epoch"]
    last_epoch = result_local.get("last_epoch", best_epoch)

    # Avaliação final em train, validation e test (modelo best após early stopping)
    y_true_train, y_pred_train, _ = evaluate_test_split(
        model=model_local,
        test_loader_local=split_bundle["train_loader"],
        device=device,
    )
    y_true_val, y_pred_val, _ = evaluate_test_split(
        model=model_local,
        test_loader_local=split_bundle["val_loader"],
        device=device,
    )
    y_true_test, y_pred_test, y_probs_local = evaluate_test_split(
        model=model_local,
        test_loader_local=split_bundle["test_loader"],
        device=device,
    )

    train_acc = accuracy_score(y_true_train, y_pred_train)
    train_f1 = f1_score(y_true_train, y_pred_train, average="macro")
    val_acc = accuracy_score(y_true_val, y_pred_val)
    val_f1 = f1_score(y_true_val, y_pred_val, average="macro")
    test_acc = accuracy_score(y_true_test, y_pred_test)
    test_f1 = f1_score(y_true_test, y_pred_test, average="macro")

    cm_train = save_confusion_matrix_epoch(
        cfg, y_true_train, y_pred_train, list(cfg.class_order), best_epoch, suffix="train",
    )
    cm_val = save_confusion_matrix_epoch(
        cfg, y_true_val, y_pred_val, list(cfg.class_order), best_epoch, suffix="val",
    )
    cm_test = save_confusion_matrix_epoch(
        cfg, y_true_test, y_pred_test, list(cfg.class_order), best_epoch, suffix="test",
    )

    # Destacar avaliação geral no final: train (~80%), validation (~10%), test (10% holdout)
    print("\n" + "=" * 70)
    print(f" {CLR_BND}{CLR_GRN}>>> AVALIAÇÃO FINAL (modelo best epoch {best_epoch}) <<<{CLR_RST}")
    print(f"  Último epoch treinado: {last_epoch}")
    print("=" * 70)
    print(f"  {CLR_CYN}Train (~80%):      Acc_Train={train_acc:.4f}  F1_Train={train_f1:.4f}{CLR_RST}  -> {cm_train.name}")
    print(f"  {CLR_MAG}Validation (~10%): Acc_Validation={val_acc:.4f}  F1_Validation={val_f1:.4f}{CLR_RST}  -> {cm_val.name}")
    print(f"  {CLR_GRN}Test (10% holdout): Acc_Test={test_acc:.4f}  F1_Test={test_f1:.4f}{CLR_RST}  -> {cm_test.name}")
    print("=" * 70 + "\n")

    # Atualizar live_metrics com resultado final (TEST SET) para o viewer
    write_live_metrics(
        output_dir,
        {
            "epoch": best_epoch,
            "last_epoch": last_epoch,
            "best_f1": result_local["best_f1"],
            "best_acc": result_local["best_acc"],
            "train_acc": train_acc,
            "val_acc": val_acc,
            "test_acc": test_acc,
            "train_f1": train_f1,
            "val_f1": val_f1,
            "test_f1": test_f1,
            "fig_confusion_matrix": str(cm_test),
            "fig_confusion_matrix_test": str(cm_test),
        },
    )

    return {
        "history": result_local["history"],
        "best_epoch": best_epoch,
        "best_acc": result_local["best_acc"],
        "best_f1": result_local["best_f1"],
        "train_acc": train_acc,
        "train_f1": train_f1,
        "val_acc": val_acc,
        "val_f1": val_f1,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "y_true": y_true_test,
        "y_pred": y_pred_test,
        "y_probs": y_probs_local,
        "output_dir": output_dir,
    }


__all__ = [
    "set_seed",
    "get_device",
    "prepare_split_and_loaders",
    "build_training_objects",
    "train_model",
    "evaluate_test_split",
    "optuna_tune_subject",
    "run_all_subjects",
    "build_run_subjects_from_loaded",
    "train_mixed",
]

