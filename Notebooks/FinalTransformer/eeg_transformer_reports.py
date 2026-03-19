from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # Backend sem GUI; evita erro "main thread is not in main loop"
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)

from .eeg_transformer_config import NotebookConfig, build_output_dir


def _ensure_output_dir(cfg: NotebookConfig) -> Path:
    out_dir = build_output_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_training_curves(cfg: NotebookConfig, history: Dict[str, List[float]]) -> Path:
    out_dir = _ensure_output_dir(cfg)
    fig_path = out_dir / "fig_training_curves.png"

    epochs = range(1, len(history.get("train_loss", [])) + 1)
    fig, ax1 = plt.subplots()

    ax1.set_title("Training and Validation Loss")
    ax1.plot(epochs, history.get("train_loss", []), label="Train Loss")
    ax1.plot(epochs, history.get("val_loss", []), label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path


def save_training_curves_epoch(
    cfg: NotebookConfig,
    history: Dict[str, List[float]],
    epoch: int,
) -> Path:
    out_dir = _ensure_output_dir(cfg)
    fig_path = out_dir / f"fig_training_curves_Epoch_{epoch}.png"

    epochs = range(1, len(history.get("train_loss", [])) + 1)
    fig, ax1 = plt.subplots()

    ax1.set_title(f"Training and Validation Loss (up to Epoch {epoch})")
    ax1.plot(epochs, history.get("train_loss", []), label="Train Loss")
    ax1.plot(epochs, history.get("val_loss", []), label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path


def save_confusion_matrix(
    cfg: NotebookConfig,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Path:
    out_dir = _ensure_output_dir(cfg)
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalização por linha (porcentagem por classe real)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_percent = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_percent = np.nan_to_num(cm_percent) * 100.0

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_percent, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", values_format=".1f", colorbar=True)
    ax.set_title("Confusion Matrix (%)")
    fig.tight_layout()
    fig_path = out_dir / "fig_confusion_matrix.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    npz_path = out_dir / "confusion_matrix_subject_level.npz"
    np.savez_compressed(npz_path, confusion_matrix=cm, class_names=np.array(class_names))
    return fig_path


def save_confusion_matrix_epoch(
    cfg: NotebookConfig,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    epoch: int,
    suffix: str = "",
    save_npz: bool = True,
) -> Path:
    """Salva confusion matrix por epoch. suffix='val' para validação, 'test' para teste.
    save_npz=False evita criar .npz durante treino (apenas png); use True na avaliação final."""
    out_dir = _ensure_output_dir(cfg)
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalização por linha (porcentagem por classe real)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_percent = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_percent = np.nan_to_num(cm_percent) * 100.0

    tag = f"_{suffix}" if suffix else ""
    # Título explícito: TEST SET para resultado final, val para validação, train para treino
    split_label = {"test": "TEST SET", "val": "VALIDATION", "train": "TRAIN"}.get(suffix, suffix or "final")
    title_suffix = f" - {split_label}" if suffix or split_label != "final" else ""

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_percent, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", values_format=".1f", colorbar=True)
    ax.set_title(f"Confusion Matrix (%) - Epoch {epoch}{title_suffix}")
    fig.tight_layout()
    fig_path = out_dir / f"fig_confusion_matrix{tag}_Epoch_{epoch}.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    if save_npz:
        npz_path = out_dir / f"confusion_matrix{tag}_Epoch_{epoch}.npz"
        np.savez_compressed(npz_path, confusion_matrix=cm, class_names=np.array(class_names))
    return fig_path


def save_classification_report(
    cfg: NotebookConfig,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Path:
    out_dir = _ensure_output_dir(cfg)
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    json_path = out_dir / "metrics_subject_level.jsonl"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f)
        f.write("\n")
    return json_path


__all__ = [
    "save_training_curves",
    "save_confusion_matrix",
    "save_classification_report",
    "save_training_curves_epoch",
    "save_confusion_matrix_epoch",
]

