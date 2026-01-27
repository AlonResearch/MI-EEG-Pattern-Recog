"""Dataset loading and preprocessing for MI3 EEG data.

This module handles loading preprocessed EEG data (NumPy or MAT),
balancing classes, and creating optimized PyTorch DataLoaders.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import scipy.io as scio
import torch
import torch.utils.data as data_utils

from mi3_eeg.config import DataConfig, Paths
from mi3_eeg.logger import logger

if TYPE_CHECKING:
    from torch.utils.data import DataLoader


@dataclass(frozen=True)
class EEGDataBundle:
    """Container for EEG data and metadata."""
    data: np.ndarray
    labels: np.ndarray
    channel_count: int
    num_classes: int
    sample_rate: int
    class_distribution: dict[str, int]


def load_dataset_from_dir(
    deriv_dir: Path,
    subject_id: str,
    reduce_rest_ratio: float = 1.0,
    random_seed: int | None = None,
) -> EEGDataBundle:
    """
    Load preprocessed EEG data. 
    Checks for NumPy files first (modern), falls back to .mat (legacy).
    """
    sub_path = deriv_dir / subject_id
    mat_path = deriv_dir / f"{subject_id}_eeg.mat"

    # 1. Try loading from NumPy (New Python Pipeline)
    if sub_path.exists() and (sub_path / "data.npy").exists():
        logger.info(f"Loading NumPy dataset from: {sub_path}")
        all_data = np.load(sub_path / "data.npy")
        all_label = np.load(sub_path / "labels.npy")
    
    # 2. Fallback to MAT file (Old MATLAB Pipeline)
    elif mat_path.exists():
        logger.info(f"Loading MAT dataset from: {mat_path}")
        mat_data = scio.loadmat(str(mat_path))
        all_data = mat_data["all_data"]
        all_label = mat_data["all_label"]
    
    else:
        raise FileNotFoundError(f"No data found for {subject_id} in {deriv_dir}")

    # Ensure labels are (N, 1)
    if all_label.ndim == 1:
        all_label = all_label.reshape(-1, 1)

    # Balance dataset if needed
    if reduce_rest_ratio < 1.0:
        logger.info(f"Balancing: Reducing Rest class by factor {reduce_rest_ratio}")
        all_data, all_label = _balance_rest_class(
            all_data, all_label, reduce_rest_ratio, random_seed
        )

    return EEGDataBundle(
        data=all_data,
        labels=all_label,
        channel_count=all_data.shape[1],
        num_classes=len(np.unique(all_label)),
        sample_rate=128,  # Standardized in preprocessing
        class_distribution=_calculate_class_distribution(all_label),
    )


def _calculate_class_distribution(labels: np.ndarray) -> dict[str, int]:
    """Calculate class distribution from labels."""
    flat_labels = labels.flatten()
    return {
        "Rest": int(np.sum(flat_labels == 0)),
        "Elbow": int(np.sum(flat_labels == 1)),
        "Hand": int(np.sum(flat_labels == 2)),
    }


def _balance_rest_class(
    data: np.ndarray,
    labels: np.ndarray,
    keep_ratio: float,
    random_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce Rest class samples to balance dataset."""
    if random_seed is not None:
        np.random.seed(random_seed)
    
    label_flat = labels.flatten()
    rest_indices = np.where(label_flat == 0)[0]
    other_indices = np.where(label_flat != 0)[0]
    
    num_rest_to_keep = int(len(rest_indices) * keep_ratio)
    selected_rest_indices = np.random.choice(
        rest_indices, size=num_rest_to_keep, replace=False
    )
    
    balanced_indices = np.concatenate((selected_rest_indices, other_indices))
    np.random.shuffle(balanced_indices)
    
    return data[balanced_indices], labels[balanced_indices]


def create_data_loader(
    data: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 64,
    shuffle: bool = True,
    drop_last: bool = False,
    device: str = "cuda",
) -> DataLoader:
    """
    Create optimized PyTorch DataLoader.
    Optimizations: num_workers for parallel CPU loading, pin_memory for fast GPU transfer.
    """
    # 1. Convert labels to LongTensor
    label_tensor = torch.LongTensor(labels.flatten()).to(device)
    
    # 2. Ensure data shape is (samples, channels, timepoints)
    if data.shape[1] >= data.shape[2]:
        data = data.swapaxes(1, 2)
    
    # 3. Add channel dimension for Conv2D: (samples, 1, channels, timepoints)
    data_tensor = torch.tensor(data, dtype=torch.float32)
    data_tensor = torch.unsqueeze(data_tensor, dim=1).to(device)
    
    # 4. Create Dataset
    dataset = data_utils.TensorDataset(data_tensor, label_tensor)
    
    # 5. Create DataLoader with Speed Optimizations
    # num_workers > 0 enables multi-process data loading
    # pin_memory=True speeds up the transfer from CPU RAM to GPU VRAM
    loader = data_utils.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=4,
        pin_memory=(device == "cuda")
    )
    
    logger.debug(f"Created DataLoader: {len(dataset)} samples on {device}")
    return loader


def load_dataset_from_config(
    config: DataConfig | None = None,
    paths: Paths | None = None,
) -> EEGDataBundle:
    """Helper to load dataset using configuration objects."""
    if config is None: config = DataConfig()
    if paths is None: paths = Paths.from_here()
    
    return load_dataset_from_dir(
        deriv_dir=paths.dataset_derivatives,
        subject_id=config.subject_id,
        reduce_rest_ratio=config.reduce_rest_ratio,
        random_seed=config.random_seed,
    )


def prepare_data_loaders(
    data_bundle: EEGDataBundle,
    config: DataConfig,
    device: str = "cuda",
) -> tuple[DataLoader, DataLoader]:
    """Split data and prepare train/test DataLoaders."""
    from sklearn.model_selection import train_test_split
    
    train_data, test_data, train_labels, test_labels = train_test_split(
        data_bundle.data,
        data_bundle.labels,
        test_size=config.test_size,
        shuffle=True,
        random_state=config.random_seed,
    )
    
    train_loader = create_data_loader(
        train_data, train_labels, batch_size=64, shuffle=True, device=device
    )
    
    test_loader = create_data_loader(
        test_data, test_labels, batch_size=64, shuffle=False, device=device
    )
    
    return train_loader, test_loader