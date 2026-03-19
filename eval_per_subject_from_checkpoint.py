import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from Converted.env_config import load_config_from_env
from Converted.eeg_transformer_config import build_config_and_snapshot
from Converted.eeg_transformer_data import load_all_subjects, build_run_subjects_from_loaded
from Converted.eeg_transformer_training import (
    get_device,
    set_seed,
    prepare_split_and_loaders,
    evaluate_test_split,
)
from Converted.eeg_transformer_model import build_model_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference from checkpoint per subject")
    parser.add_argument("--run-tag", default="20260317_203822", help="Run directory tag (e.g. 20260318_164456)")
    parser.add_argument("--subject-id", type=str, help="Run only on this subject (e.g. sub-018)")
    parser.add_argument(
        "--output-subdir",
        default="inference_from_checkpoint_last_state_seedmatch",
        help="Output folder inside the run's `checkpoints/` directory.",
    )
    args = parser.parse_args()

    run_tag = args.run_tag
    run_dir = (
        Path("reports/comparison_ready/eeg_transformer") / run_tag
    ).resolve()
    ckpt_state_path = run_dir / "checkpoints" / "last_state.pth"

    if not ckpt_state_path.exists():
        print(f"Checkpoint não encontrado: {ckpt_state_path}")
        return

    print(f"Usando checkpoint: {ckpt_state_path}")

    # Carrega config e dados brutos (respeita SUBJECT_START/SUBJECT_END do .env)
    cfg = load_config_from_env()
    cfg, selected_mat_files, config_hash, snapshot = build_config_and_snapshot(cfg)
    print(f"Config hash (eval): {config_hash}")
    print("Arquivos MAT selecionados para esta avaliação:")
    for p in selected_mat_files:
        print("  -", p)

    loaded_data_parts, loaded_label_parts, valid_paths, _ = load_all_subjects(
        cfg,
        selected_mat_files,
    )
    run_subjects = build_run_subjects_from_loaded(
        cfg,
        loaded_data_parts,
        loaded_label_parts,
        valid_paths,
    )

    # Match the training split logic:
    # - train_all_subjects enumerates subjects (start=1)
    # - uses seed_offset=run_idx and set_seed(cfg.seed + run_idx)
    seed_offset_by_sid = {
        run_item["subject_id"]: run_idx for run_idx, run_item in enumerate(run_subjects, start=1)
    }

    if args.subject_id:
        run_subjects = [r for r in run_subjects if r["subject_id"] == args.subject_id]
        if not run_subjects:
            print(f"Subject {args.subject_id} not found in loaded data.")
            return

    device = get_device()

    # Reconstrói o modelo e carrega o estado treinado
    model = build_model_from_config(cfg, device)
    state_dict = torch.load(ckpt_state_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print(f"\nRodando avaliação final por sujeito a partir do checkpoint em {device}...")

    infer_out_dir = ckpt_state_path.parent / args.output_subdir
    infer_out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saída (inferência) em: {infer_out_dir}")

    for run_item in run_subjects:
        sid = run_item["subject_id"]
        run_idx = seed_offset_by_sid[sid]
        subject_data = run_item["data"].astype(np.float32)
        subject_labels = run_item["labels"].astype(np.int64).squeeze()

        print(f"\n[Sujeito {sid}]")
        set_seed(cfg.seed + run_idx)
        split_bundle = prepare_split_and_loaders(
            cfg,
            subject_data,
            subject_labels,
            seed_offset=run_idx,  # mesma seed_offset usada no treino para este subject
        )

        y_true_s, y_pred_s, _ = evaluate_test_split(
            model,
            test_loader_local=split_bundle["test_loader"],
            device=device,
        )

        cm = confusion_matrix(y_true_s, y_pred_s)
        cm_percent = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_percent *= 100.0

        acc_s = np.mean(y_true_s == y_pred_s)
        print(f"  acc={acc_s:.3f}")

        # --- PLOTAGEM COMBINADA (Counts e Percent) ---
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # 1. Matriz em Contagens (Counts - quantos trials em cada classe no Test Set)
        # O usuário pediu "quantos números tá usando pra chegar a aquela porcentagem"
        disp_counts = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=list(cfg.class_order),
        )
        disp_counts.plot(ax=axes[0], cmap="Blues", values_format="d", colorbar=True)
        axes[0].set_title(f"{sid} Confusion Matrix (Counts / Test Set)")

        # 2. Matriz em Porcentagem (Normalized)
        disp_percent = ConfusionMatrixDisplay(
            confusion_matrix=cm_percent,
            display_labels=list(cfg.class_order),
        )
        disp_percent.plot(ax=axes[1], cmap="Blues", values_format=".2f", colorbar=True)
        axes[1].set_title(f"{sid} Confusion Matrix (Normalized) [%]")

        # Informações sobre o dataset total deste subject
        total_trials_dataset = len(subject_labels)
        test_trials = len(y_true_s)
        fig.suptitle(
            f"Subject {sid} | Dataset Total Trials: {total_trials_dataset} | Test Split Trials: {test_trials}\n"
            f"Accuracy (Checkpoint): {acc_s * 100:.2f}%",
            fontsize=14,
            fontweight='bold'
        )

        fig.tight_layout(rect=[0, 0.03, 1, 0.95]) # Ajusta para caber o suptitle

        # Salva o arquivo final
        out_path = infer_out_dir / f"fig_confusion_matrix_{sid}_checkpoint_combined.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        npz_path = infer_out_dir / f"confusion_matrix_subject_level_{sid}_checkpoint.npz"
        np.savez_compressed(
            npz_path,
            confusion_matrix=cm,
            class_names=np.array(list(cfg.class_order)),
        )

        print(f"  Salvo: {out_path}")


if __name__ == "__main__":
    main()

