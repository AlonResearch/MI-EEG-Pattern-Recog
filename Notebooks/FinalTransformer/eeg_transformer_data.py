from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import scipy.io as scio
import h5py

from .eeg_transformer_config import (
    NotebookConfig,
    candidate_derivative_dirs,
    extract_subject_id,
    infer_subject_id_and_sampling_rate,
)


def inspect_mat_file(mat_path: str) -> Tuple[bool, str]:
    path = Path(mat_path)
    if not path.exists():
        return False, "missing_file"

    try:
        with h5py.File(path, "r") as f:
            has_data = "all_data" in f
            has_label = "all_label" in f
            if has_data and has_label:
                return True, "h5:all_data+all_label"
            return False, "h5:missing_required_keys"
    except OSError:
        try:
            mat = scio.loadmat(path)
            has_data = "all_data" in mat
            has_label = "all_label" in mat
            if has_data and has_label:
                return True, "mat:all_data+all_label"
            return False, "mat:missing_required_keys"
        except Exception as exc:  # noqa: BLE001
            return False, f"unreadable:{type(exc).__name__}"


def load_single_mat(mat_path: str, length: int, channels: int) -> Tuple[np.ndarray, np.ndarray]:
    if not Path(mat_path).exists():
        raise FileNotFoundError(f"MAT file not found: {mat_path}. Download dataset: README.md#preprocessed-200hz-derivatives-download")

    try:
        with h5py.File(mat_path, "r") as f:
            all_data = np.array(f["all_data"]).astype(np.float32)
            all_label = np.array(f["all_label"]).astype(np.int64)
            all_data = np.transpose(all_data, (2, 0, 1))
            all_label = all_label.squeeze()
            return all_data, all_label
    except OSError:
        mat = scio.loadmat(mat_path)
        all_data = mat["all_data"].astype(np.float32)
        all_label = mat["all_label"].astype(np.int64)
        if (
            all_data.ndim == 3
            and all_data.shape[1] == length
            and all_data.shape[2] == channels
        ):
            all_data = np.transpose(all_data, (0, 2, 1))
        return all_data, all_label.squeeze()


def load_all_subjects(
    cfg: NotebookConfig,
    selected_mat_files: List[str],
) -> Tuple[List[np.ndarray], List[np.ndarray], List[str], bool]:
    print("Loading data...")
    print()

    valid_paths: List[str] = []
    invalid_paths: List[Tuple[str, str]] = []

    for mat_file in selected_mat_files:
        is_valid, reason = inspect_mat_file(mat_file)
        if is_valid:
            valid_paths.append(mat_file)
        else:
            invalid_paths.append((mat_file, reason))

    print(f"Validation summary: valid={len(valid_paths)}, invalid={len(invalid_paths)}")
    for bad_path, reason in invalid_paths:
        print(f"  INVALID: {bad_path} ({reason})")

    if not valid_paths:
        searched_dirs = [str(p) for p in candidate_derivative_dirs(cfg)]
        details = [
            "No valid subject files available after validation gate. Download preprocessed derivatives: README.md#preprocessed-200hz-derivatives-download",
            f"Requested subject span: sub-{cfg.subject_start:03d}..sub-{cfg.subject_end:03d}",
            "Checked derivative directories:",
            *[f"  - {p}" for p in searched_dirs],
            "Hint: set MI3_DERIVATIVES_DIR in Notebooks/FinalTransformer/.env to your .mat folder. See README.md#preprocessed-200hz-derivatives-download",
        ]
        raise FileNotFoundError("\n".join(details))

    loaded_data_parts: List[np.ndarray] = []
    loaded_label_parts: List[np.ndarray] = []
    expected_shape: Tuple[int, int] | None = None

    for mat_file in valid_paths:
        path_obj = Path(mat_file)
        print(f"Loading: {path_obj}")
        data_part, label_part = load_single_mat(str(path_obj), cfg.length, cfg.channels)

        if data_part.ndim != 3:
            print(f"  Skipping invalid ndim: {data_part.ndim}")
            continue

        current_shape = (data_part.shape[1], data_part.shape[2])
        if expected_shape is None:
            expected_shape = current_shape
        if current_shape != expected_shape:
            print(f"  Skipping shape mismatch: got {current_shape}, expected {expected_shape}")
            continue

        loaded_data_parts.append(data_part)
        loaded_label_parts.append(label_part)
        print(f"  Loaded shape: data={data_part.shape}, labels={label_part.shape}")

    if not loaded_data_parts:
        raise ValueError("No compatible subject files remained after shape checks")

    print("\nPer-subject data summary:")
    for idx, (data_part, label_part) in enumerate(
        zip(loaded_data_parts, loaded_label_parts),
        start=1,
    ):
        sid = extract_subject_id(Path(valid_paths[idx - 1]).name)
        class_counts = [int(np.sum(label_part == c)) for c in range(cfg.num_classes)]
        print(
            f"  [{idx}] {sid}: data={data_part.shape}, "
            f"labels={label_part.shape}, classes={class_counts}",
        )

    return loaded_data_parts, loaded_label_parts, valid_paths, True


def build_run_subjects_from_loaded(
    cfg: NotebookConfig,
    loaded_data_parts: List[np.ndarray],
    loaded_label_parts: List[np.ndarray],
    valid_paths: List[str],
):
    run_subjects = []
    for idx, mat_path in enumerate(valid_paths):
        sid, sr = infer_subject_id_and_sampling_rate(mat_path, cfg.preferred_sampling_rate_hz)
        run_subjects.append(
            {
                "subject_id": sid,
                "sampling_rate": sr,
                "mat_path": mat_path,
                "data": loaded_data_parts[idx],
                "labels": loaded_label_parts[idx],
            }
        )
    return run_subjects


def build_mixed_dataset(
    cfg: NotebookConfig,
    loaded_data_parts: List[np.ndarray],
    loaded_label_parts: List[np.ndarray],
    valid_paths: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate all subjects into a single dataset, keeping subject ids."""
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    subj_ids: List[str] = []

    for path, data, labels in zip(valid_paths, loaded_data_parts, loaded_label_parts):
        sid = extract_subject_id(Path(path).name)
        X_list.append(data.astype(np.float32))
        y_list.append(labels.astype(np.int64).squeeze())
        subj_ids.extend([sid] * data.shape[0])

    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    subj_ids_arr = np.array(subj_ids)

    print(
        f"Mixed dataset: X_all={X_all.shape}, y_all={y_all.shape}, "
        f"subjects={len(np.unique(subj_ids_arr))}"
    )
    return X_all, y_all, subj_ids_arr

