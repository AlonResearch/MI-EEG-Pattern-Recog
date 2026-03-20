"""
eeg_transformer_console.py

All user-facing print / display helpers for the training pipeline.
Training logic in eeg_transformer_training.py imports from here,
keeping the core loop clean and readable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch # and types

CLR_RST = "\033[0m"
CLR_BND = "\033[1m"
CLR_GRN = "\033[92m"
CLR_YLW = "\033[93m"
CLR_BLU = "\033[94m"
CLR_CYN = "\033[96m"
CLR_MAG = "\033[95m"
CLR_RED = "\033[91m"

_SEP  = "=" * 70
_SEP2 = "-" * 70


# ─── Epoch / Training ─────────────────────────────────────────────────────────

def print_training_header() -> None:
    print(f"\n{_SEP}")
    print("STARTING TRAINING")
    print(f"{_SEP}\n")


def print_epoch(
    epoch: int,
    total_epochs: int,
    train_loss: float,
    val_loss: float,
    train_acc: float,
    val_f1: float,
    current_lr: float,
    marker: str,
) -> None:
    print(
        f" {CLR_BND}Epoch {epoch:03d}/{total_epochs}{CLR_RST} | "
        f"{CLR_YLW}Train_Loss: {train_loss:.4f} Val_Loss: {val_loss:.4f}{CLR_RST} | "
        f"{CLR_GRN}Acc_Train: {train_acc:.3f}{CLR_RST} "
        f"{CLR_MAG}F1_Validation: {val_f1:.3f}{CLR_RST} | "
        f"LR: {current_lr:.2e}{marker}"
    )


def print_early_stop(epoch: int) -> None:
    print(f"\n{CLR_YLW}Early stopping triggered at epoch {epoch}{CLR_RST}")


def print_training_complete(
    last_epoch: int,
    best_epoch: int,
    best_acc: float,
    best_f1: float,
    runtime_sec: float,
) -> None:
    print(f"\n{_SEP}")
    print("TRAINING COMPLETE")
    print(_SEP)
    print(f"Last Epoch:  {last_epoch}")
    print(f"Best Epoch:  {best_epoch} (melhor Val F1, modelo restaurado)")
    print(f"Best Val Accuracy: {best_acc:.4f}")
    print(f"Best Val F1-Score: {best_f1:.4f}")
    print(f"Runtime (sec): {runtime_sec:.2f}")
    print(_SEP)


# ─── Subject run ──────────────────────────────────────────────────────────────

def print_subjects_list(run_subjects: List[Dict]) -> None:
    print(f"\nRun subjects resolved: {len(run_subjects)}")
    for item in run_subjects:
        print(f"  - {item['subject_id']} ({item['sampling_rate']}Hz)")


def print_subject_start(run_idx: int, total: int, sid: str) -> None:
    print(f"\n[{run_idx}/{total}] Running subject: {CLR_CYN}{sid}{CLR_RST}")


def print_tuning_start(tuning_subject_id: str) -> None:
    print(f"\nRunning Optuna only on {CLR_CYN}{tuning_subject_id}{CLR_RST} (global params for all subjects)...")


def print_tuning_result(subject_key: str, best_value: float, best_params: Dict) -> None:
    print(f"  Best for {subject_key}: val_f1={best_value:.4f}, params={best_params}")


def print_param_source(tuned_params_file: Path, global_param_source: str) -> None:
    print(f"Saved global batch parameters: {tuned_params_file}")
    print(f"Global param source: {global_param_source}")


# ─── Final evaluation (mixed mode) ────────────────────────────────────────────

def print_mixed_final_eval(
    best_epoch: int,
    last_epoch: int,
    train_acc: float,
    train_f1: float,
    val_acc: float,
    val_f1: float,
    test_acc: float,
    test_f1: float,
    cm_train: Path,
    cm_val: Path,
    cm_test: Path,
) -> None:
    print(f"\n{_SEP}")
    print(f" {CLR_BND}{CLR_GRN}>>> AVALIAÇÃO FINAL (modelo best epoch {best_epoch}) <<<{CLR_RST}")
    print(f"  Último epoch treinado: {last_epoch}")
    print(_SEP)
    print(f"  {CLR_CYN}Train (~80%):       Acc={train_acc:.4f}  F1={train_f1:.4f}{CLR_RST}  -> {cm_train.name}")
    print(f"  {CLR_MAG}Validation (~10%):  Acc={val_acc:.4f}  F1={val_f1:.4f}{CLR_RST}  -> {cm_val.name}")
    print(f"  {CLR_GRN}Test (10% holdout): Acc={test_acc:.4f}  F1={test_f1:.4f}{CLR_RST}  -> {cm_test.name}")
    print(_SEP)


def print_external_test(
    ext_sid: str,
    ext_acc: float,
    ext_f1: float,
    cm_ext: Path,
) -> None:
    print(f"\n{_SEP2}")
    print(f" {CLR_BND}{CLR_CYN}>>> TESTE REAL (Sujeito Desconhecido: {ext_sid}) <<<{CLR_RST}")
    print(_SEP2)
    print(f"  {CLR_CYN}Real-World Acc ({ext_sid}): {ext_acc:.4f}{CLR_RST}")
    print(f"  {CLR_MAG}Real-World F1  ({ext_sid}): {ext_f1:.4f}{CLR_RST}")
    print(f"  Confusion Matrix: {cm_ext.name}")
    print(_SEP2 + "\n")


def print_nan_warning(context: str, step: int) -> None:
    print(f"{CLR_YLW}\n[WARNING] NaN {context} at step {step+1}, skipping.{CLR_RST}")


def print_vram_usage(label: str, size_bytes: int) -> None:
    size_mb = size_bytes / (1024 * 1024)
    print(f"{CLR_MAG}[VRAM]{CLR_RST} {label}: {CLR_BND}{size_mb:.2f} MB{CLR_RST}")


def print_subject_ranking_header(model_name: str) -> None:
    print(f"\n[{model_name}] Generating per-subject accuracy ranking...")
