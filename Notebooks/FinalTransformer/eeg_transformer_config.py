from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import hashlib
import json
import os
import re
from typing import Iterable, List, Tuple


@dataclass
class NotebookConfig:
    schema_version: str = "1.0"
    model_name: str = "eeg_transformer"
    run_tag: str = datetime.now().strftime("%Y%m%d_%H%M%S")

    subject_mode: str = "batch"  # single | batch
    mat_path: str = "Datasets/MI3/derivatives/sub-011_eeg200hz.mat"
    mi3_derivatives_dir: str | None = None
    subject_subset: List[str] | None = None

    epochs: int = 50
    subject_start: int = 1
    subject_end: int = 25
    preferred_sampling_rate_hz: int = 200

    enable_tuning: bool = True
    n_trials: int = 30
    tune_subjects: List[str] | None = None
    tune_fail_fast: bool = False
    tune_max_epochs: int = 50
    tuning_subject_id: str = "sub-014"

    seed: int = 42
    batch_size: int = 48
    early_stop_patience: int = 50
    early_stop_min_delta: float = 5e-4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    clip_norm: float = 1.0

    d_model: int = 512
    nhead: int = 16
    num_layers: int = 6
    dim_feedforward: int = 2048
    dropout: float = 0.1

    num_classes: int = 3
    channels: int = 62
    length: int = 800
    class_order: Tuple[str, str, str] = ("Rest", "Elbow", "Hand")
    rest_percentage: float = 0.6
    label_smoothing: float = 0.1

    deterministic_mode: bool = True
    device_preference: str = "auto"
    output_root: str = "Notebooks/reports/comparison_ready"
    overwrite: bool = False
    continue_on_error: bool = True
    viewer_port: int = 8765
    save_model_every: int = 20

    # AMP (BF16) – acelera passo inteiro (forward + backward + optimizer) e reduz VRAM
    use_amp: bool = True

    split_strategy: str = "stratified_train_val_test"
    val_size: float = 0.1
    test_size: float = 0.1
    split_seed: int = 42

    # DataLoader performance tuning
    num_workers: int = 4
    pin_memory: bool = True

    # Diretório separado para modelos (checkpoints compactos)
    models_root: str = "output/models"

    # Optional runtime cache used by mixed-mode validation path.
    run_subjects_raw: list | None = None


def repo_root_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_from_repo_root(path_str: str) -> Path:
    p = Path(path_str).expanduser()
    if p.is_absolute():
        return p
    return repo_root_dir() / p


def infer_subject_id_and_sampling_rate(
    mat_path: str, default_sampling_rate: int = 200
) -> Tuple[str, int]:
    stem = Path(mat_path).stem.lower()
    subject_id = stem.split("_")[0] if stem.startswith("sub-") else "sub-unknown"

    sampling_rate = default_sampling_rate
    if "eeg200hz" in stem:
        sampling_rate = 200
    elif "eeg90hz" in stem:
        sampling_rate = 90

    return subject_id, sampling_rate


def extract_subject_id(filename: str) -> str:
    match = re.search(r"(sub-\d+)", filename.lower())
    if match:
        return match.group(1)
    return Path(filename).stem.lower()


def candidate_derivative_dirs(config: NotebookConfig | None = None) -> List[Path]:
    cwd = Path.cwd().resolve()
    candidates: List[Path] = []

    if config and config.mi3_derivatives_dir:
        candidates.append(resolve_from_repo_root(config.mi3_derivatives_dir))

    # Repository-root canonical location for clone-friendly defaults.
    candidates.append(repo_root_dir() / "Datasets" / "MI3" / "derivatives")

    for base in [cwd, *cwd.parents[:4]]:
        candidates.append(base / "Datasets" / "MI3" / "derivatives")

    env_path = os.getenv("MI3_DERIVATIVES_DIR")
    if env_path:
        candidates.insert(0, Path(env_path).expanduser())

    candidates.append(Path("/content"))

    unique: List[Path] = []
    seen: set[str] = set()
    for path in candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def _select_best_candidate(
    existing: Path,
    candidate: Path,
    preferred_sampling_rate: int,
) -> Path:
    def flags(p: Path) -> Tuple[bool, bool]:
        name = p.name.lower()
        is_standardized = "eeg200hz" in name or "eeg90hz" in name
        is_preferred = f"eeg{preferred_sampling_rate}hz" in name
        return is_standardized, is_preferred

    ex_std, ex_pref = flags(existing)
    ca_std, ca_pref = flags(candidate)

    if ca_pref and not ex_pref:
        return candidate
    if ca_std and not ex_std:
        return candidate
    if (ca_pref == ex_pref) and (ca_std == ex_std):
        return min(existing, candidate)
    return existing


def discover_subject_files(config: NotebookConfig) -> Tuple[List[str], List[str]]:
    target_subjects = {f"sub-{i:03d}" for i in range(config.subject_start, config.subject_end + 1)}
    subject_files: dict[str, Path] = {}
    discovery_log: List[str] = []

    for base_dir in candidate_derivative_dirs(config):
        if not base_dir.exists():
            discovery_log.append(f"missing_dir:{base_dir}")
            continue

        all_files = sorted(base_dir.glob("*.mat"))
        if not all_files:
            discovery_log.append(f"no_mat_files:{base_dir}")
            continue

        discovery_log.append(f"scan_dir:{base_dir} files={len(all_files)}")

        for f in all_files:
            sid = extract_subject_id(f.name)
            if sid not in target_subjects:
                continue

            if sid not in subject_files:
                subject_files[sid] = f
                continue

            subject_files[sid] = _select_best_candidate(
                subject_files[sid],
                f,
                config.preferred_sampling_rate_hz,
            )

        if len(subject_files) >= len(target_subjects):
            break

    selected = [subject_files[sid] for sid in sorted(subject_files.keys())]
    if not selected:
        fallback = resolve_from_repo_root(config.mat_path)
        for base_dir in candidate_derivative_dirs(config):
            candidate = base_dir / fallback.name
            if candidate.exists():
                fallback = candidate
                break
        discovery_log.append(f"fallback:{fallback}")
        return [str(fallback)], discovery_log

    return [str(p) for p in selected], discovery_log


def build_config_and_snapshot(
    cfg: NotebookConfig | None = None,
    selected_mat_files: Iterable[str] | None = None,
) -> Tuple[NotebookConfig, List[str], str, dict]:
    cfg = cfg or NotebookConfig()

    if cfg.split_strategy != "stratified_train_val_test":
        raise AssertionError("Split strategy drift detected")
    if abs(cfg.val_size - 0.1) > 1e-9:
        raise AssertionError("val_size drift detected")
    if abs(cfg.test_size - 0.1) > 1e-9:
        raise AssertionError("test_size drift detected")
    if cfg.split_seed != 42:
        raise AssertionError("split_seed drift detected")

    if selected_mat_files is None:
        selected_mat_files, discovery_log = discover_subject_files(cfg)
    else:
        discovery_log = []

    mat_path = selected_mat_files[0] if selected_mat_files else cfg.mat_path
    subject_id, sampling_rate = infer_subject_id_and_sampling_rate(
        mat_path, cfg.preferred_sampling_rate_hz
    )

    snapshot = asdict(cfg)
    snapshot["subject_id"] = subject_id
    snapshot["sampling_rate"] = sampling_rate
    snapshot["selected_mat_files"] = list(selected_mat_files)
    snapshot["discovery_log"] = discovery_log

    config_hash = hashlib.sha256(
        json.dumps(snapshot, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]

    snapshot["config_hash"] = config_hash

    return cfg, list(selected_mat_files), config_hash, snapshot


def build_output_dir(cfg: NotebookConfig) -> Path:
    return Path(cfg.output_root) / cfg.model_name / cfg.run_tag


def build_models_dir(cfg: NotebookConfig) -> Path:
    """
    Diretório para salvar modelos compactos.

    Usa um nível por modelo e um nível por dia (YYYYMMDD) derivado do run_tag,
    para evitar criar dezenas de pastas diferentes ao longo do dia.
    """
    date_prefix = cfg.run_tag[:8]  # YYYYMMDD
    return Path(cfg.models_root) / cfg.model_name / date_prefix

