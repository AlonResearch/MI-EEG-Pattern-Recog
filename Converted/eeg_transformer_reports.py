from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # Backend sem GUI; evita erro "main thread is not in main loop"
import matplotlib.pyplot as plt
import torch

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


def save_confusion_matrix(
    cfg: NotebookConfig,
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    class_names: List[str],
) -> Path:
    # Redirecionado para a versão _epoch com suffix e epoch padrão
    return save_confusion_matrix_epoch(cfg, y_true, y_pred, class_names, 0, suffix="final")


def save_confusion_matrix_epoch(
    cfg: NotebookConfig,
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    class_names: List[str],
    epoch: int,
    suffix: str = "",
    save_npz: bool = False,
) -> Path:
    """Salva confusion matrix DUPLA usando PyTorch para os cálculos."""
    out_dir = _ensure_output_dir(cfg)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # --- Cálculo da Matriz de Confusão em Torch (Vectorized) ---
    num_classes = len(class_names)
    indices = y_true.view(-1) * num_classes + y_pred.view(-1)
    cm = torch.bincount(indices, minlength=num_classes**2).reshape(num_classes, num_classes)
    
    # Per-row normalization (%)
    row_sums = cm.sum(dim=1, keepdim=True)
    cm_percent = (cm.float() / row_sums.clamp(min=1e-8)) * 100.0
    
    # Move to CPU for plotting
    cm_np = cm.cpu().numpy()
    cm_perc_np = cm_percent.cpu().numpy()
    
    import itertools
    import numpy as np_plot # Local import for matplotlib compatibility
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
    
    # --- 1. Matriz de Quantidade (Raw) ---
    im1 = ax1.imshow(cm_np, interpolation="nearest", cmap="Blues")
    ax1.set_title(f"Confusion Matrix (Counts)\nEpoch {epoch} - {suffix.upper()}", fontsize=12, fontweight="bold")
    ax1.set_xticks(range(len(class_names)))
    ax1.set_yticks(range(len(class_names)))
    ax1.set_xticklabels(class_names)
    ax1.set_yticklabels(class_names)
    ax1.set_ylabel("True label")
    ax1.set_xlabel("Predicted label")
    
    # Texto para ax1
    thresh1 = cm_np.max() / 2.
    for i, j in itertools.product(range(num_classes), range(num_classes)):
        color = "white" if cm_np[i, j] > thresh1 else "black"
        ax1.text(j, i, format(cm_np[i, j], "d"), ha="center", va="center", color=color, fontweight="bold")

    # --- 2. Matriz de Porcentagem (%) ---
    im2 = ax2.imshow(cm_perc_np, interpolation="nearest", cmap="Greens")
    ax2.set_title(f"Confusion Matrix (%)\nNormalized per Row", fontsize=12, fontweight="bold")
    ax2.set_xticks(range(len(class_names)))
    ax2.set_yticks(range(len(class_names)))
    ax2.set_xticklabels(class_names)
    ax2.set_yticklabels(class_names)
    ax2.set_ylabel("True label")
    ax2.set_xlabel("Predicted label")
    
    # Texto para ax2
    thresh2 = cm_perc_np.max() / 2.
    for i, j in itertools.product(range(num_classes), range(num_classes)):
        color = "white" if cm_perc_np[i, j] > thresh2 else "black"
        ax2.text(j, i, f"{cm_perc_np[i, j]:.1f}%", ha="center", va="center", color=color, fontweight="bold")

    fig.tight_layout()
    
    # Nome limpo, salvo em 'plots/'
    tag = f"_{suffix}" if suffix else ""
    epoch_tag = f"_Epoch_{epoch}" if epoch > 0 else ""
    fig_path = plots_dir / f"fig_confusion_matrix{tag}{epoch_tag}.png"
    
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    if save_npz:
        npz_dir = out_dir / "checkpoints"
        npz_dir.mkdir(parents=True, exist_ok=True)
        npz_path = npz_dir / f"cm{tag}{epoch_tag}.npz"
        np.savez_compressed(npz_path, confusion_matrix=cm, class_names=np.array(class_names))
    
    return fig_path


def plot_ranked_accuracy(
    cfg: NotebookConfig,
    results: List[Dict],
    title: str = "Classification Accuracy by Subject",
    filename: str = "summary_accuracy_all_subjects_ranked.png",
) -> Path:
    """Gera o grafo de ranking de acurácia de todos os sujeitos (Horizontal)."""
    out_dir = _ensure_output_dir(cfg)
    fig_path = out_dir / filename

    # Extrair IDs e Acurácias
    subject_ids = [r["subject_id"] for r in results]
    accuracies = [r.get("best_acc", r.get("test_acc", 0.0)) for r in results]
    
    # Converter para porcentagem
    accuracies_pct = [acc * 100.0 for acc in accuracies]
    
    # Ordenar por acurácia (crescente para que o barh mostre a maior no topo)
    sorted_pairs = sorted(zip(subject_ids, accuracies_pct), key=lambda x: x[1])
    sorted_ids, sorted_accs = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Definir cores baseadas nos limites solicitados
    # Verde (>60), Laranja (50-60), Vermelho (<50)
    colors = []
    for acc in sorted_accs:
        if acc > 60:
            colors.append("#2ecc71") # Green
        elif acc >= 50:
            colors.append("#f39c12") # Orange
        else:
            colors.append("#e74c3c") # Red

    bars = ax.barh(sorted_ids, sorted_accs, color=colors, edgecolor="black", height=0.7)
    
    # Título principal
    ax.set_title(title, fontsize=18, fontweight="bold", pad=20)
    
    # Eixo X: 0 a 100
    ax.set_xlabel("Overall Accuracy (%)", fontsize=14, labelpad=10)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 10))
    
    # Eixo Y: Subjects
    ax.set_yticks(range(len(sorted_ids)))
    ax.set_yticklabels(sorted_ids, fontsize=11)
    
    # Linha vertical tracejada em 50%
    ax.axvline(50, color="gray", linestyle="--", alpha=0.5, linewidth=1)
    
    # Grid sutil
    ax.grid(axis='x', linestyle=':', alpha=0.3)
    
    # Adicionar labels de valor no final de cada barra
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 1, bar.get_y() + bar.get_height()/2,
                f"{width:.1f}%", va='center', fontsize=10, fontweight='bold')

    # Rodapé: "EEG Transformers"
    fig.text(0.5, 0.01, "EEG Transformers", ha="center", fontsize=12, style='italic', color='gray')

    # Remover bordas desnecessárias
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path


def save_classification_report(
    cfg: NotebookConfig,
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    class_names: List[str],
) -> Path:
    """Saves a simple JSON report without sklearn."""
    out_dir = _ensure_output_dir(cfg)
    # Basic metrics per class
    report = {"accuracy": float((y_true == y_pred).float().mean())}
    for i, name in enumerate(class_names):
        tp = ((y_true == i) & (y_pred == i)).sum().item()
        fp = ((y_true != i) & (y_pred == i)).sum().item()
        fn = ((y_true == i) & (y_pred != i)).sum().item()
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * (precision * recall) / (precision + recall + 2e-8)
        report[name] = {"precision": precision, "recall": recall, "f1-score": f1, "support": int((y_true == i).sum())}
    
    json_path = out_dir / "metrics_subject_level.jsonl"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return json_path


__all__ = [
    "save_training_curves",
    "save_confusion_matrix",
    "save_classification_report",
    "save_confusion_matrix_epoch",
    "plot_ranked_accuracy",
]

