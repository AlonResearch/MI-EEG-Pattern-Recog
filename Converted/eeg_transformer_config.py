from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from dotenv import load_dotenv

# Load .env once at import time so every os.getenv() below picks it up
_ENV_PATH = Path(__file__).with_name(".env")
if _ENV_PATH.exists():
    load_dotenv(_ENV_PATH, override=True)


def _env_str(key: str, default: str) -> str:
    return os.getenv(key, default)

def _env_int(key: str, default: int) -> int:
    v = os.getenv(key)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        return default

def _env_float(key: str, default: float) -> float:
    v = os.getenv(key)
    if v is None:
        return default
    try:
        return float(v)
    except ValueError:
        return default

def _env_bool(key: str, default: bool) -> bool:
    v = os.getenv(key)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass
class NotebookConfig:
    # ── Identity ──────────────────────────────────────────────────────────────
    schema_version: str = "1.0"
    model_name: str        = field(default_factory=lambda: _env_str("MODEL_NAME", "eeg_transformer"))
    run_tag: str           = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))

    # ── Data discovery ────────────────────────────────────────────────────────
    mat_path: str                  = "Datasets/MI3/derivatives/sub-011_eeg200hz.mat"
    subject_start: int             = field(default_factory=lambda: _env_int("SUBJECT_START", 1))
    subject_end: int               = field(default_factory=lambda: _env_int("SUBJECT_END", 25))
    preferred_sampling_rate_hz: int = field(default_factory=lambda: _env_int("PREFERRED_SAMPLING_RATE_HZ", 200))

    # ── Training ──────────────────────────────────────────────────────────────
    epochs: int            = field(default_factory=lambda: _env_int("EPOCHS", 50))
    batch_size: int        = field(default_factory=lambda: _env_int("BATCH_SIZE", 48))
    learning_rate: float   = field(default_factory=lambda: _env_float("LEARNING_RATE", 1e-4))
    weight_decay: float    = field(default_factory=lambda: _env_float("WEIGHT_DECAY", 1e-4))
    clip_norm: float       = field(default_factory=lambda: _env_float("CLIP_NORM", 1.0))
    seed: int              = 42
    use_amp: bool          = field(default_factory=lambda: _env_bool("USE_AMP", True))

    # ── Regularisation ────────────────────────────────────────────────────────
    dropout: float         = field(default_factory=lambda: _env_float("DROPOUT", 0.1))
    label_smoothing: float = field(default_factory=lambda: _env_float("LABEL_SMOOTHING", 0.1))
    rest_percentage: float = field(default_factory=lambda: _env_float("REST_PERCENTAGE", 0.6))

    # ── Data Augmentation ─────────────────────────────────────────────────────
    augment_enabled: bool       = field(default_factory=lambda: _env_bool("AUGMENT_ENABLED", False))
    augment_prob: float          = field(default_factory=lambda: _env_float("AUGMENT_PROB", 0.5))
    augment_gaussian_std: float  = field(default_factory=lambda: _env_float("AUGMENT_GAUSSIAN_STD", 0.01))
    augment_scaling_range: float = field(default_factory=lambda: _env_float("AUGMENT_SCALING_RANGE", 0.1))
    augment_channel_dropout: bool = field(default_factory=lambda: _env_bool("AUGMENT_CHANNEL_DROPOUT", True))
    augment_freq_mask: bool       = field(default_factory=lambda: _env_bool("AUGMENT_FREQ_MASK", True))
    augment_time_shift: bool      = field(default_factory=lambda: _env_bool("AUGMENT_TIME_SHIFT", True))
    augment_segment_recomb: bool  = field(default_factory=lambda: _env_bool("AUGMENT_SEGMENT_RECOMB", True))

    # ── Sliding Window ────────────────────────────────────────────────────────
    sliding_window_enabled: bool  = field(default_factory=lambda: _env_bool("SLIDING_WINDOW_ENABLED", False))
    sliding_window_size: int      = field(default_factory=lambda: _env_int("SLIDING_WINDOW_SIZE", 700))
    sliding_window_stride: int    = field(default_factory=lambda: _env_int("SLIDING_WINDOW_STRIDE", 50))

    # ── LR Warmup ─────────────────────────────────────────────────────────────
    warmup_fraction: float = field(default_factory=lambda: _env_float("WARMUP_FRACTION", 0.05))

    # ── Early stopping ────────────────────────────────────────────────────────
    early_stop_patience: int       = field(default_factory=lambda: _env_int("EARLY_STOP_PATIENCE", 50))
    early_stop_min_delta: float    = field(default_factory=lambda: _env_float("EARLY_STOP_MIN_DELTA", 5e-4))

    # ── Transformer architecture ───────────────────────────────────────────────
    d_model: int           = field(default_factory=lambda: _env_int("D_MODEL", 512))
    nhead: int             = field(default_factory=lambda: _env_int("NHEAD", 16))
    num_layers: int        = field(default_factory=lambda: _env_int("NUM_LAYERS", 6))
    dim_feedforward: int   = field(default_factory=lambda: _env_int("DIM_FEEDFORWARD", 2048))

    # ── Signal dimensions ─────────────────────────────────────────────────────
    num_classes: int       = 3
    channels: int          = field(default_factory=lambda: _env_int("CHANNELS", 62))
    length: int            = field(default_factory=lambda: _env_int("CONTEXT_LENGTH", 800))
    class_order: Tuple[str, str, str] = ("Rest", "Elbow", "Hand")

    # ── Optuna tuning ─────────────────────────────────────────────────────────
    enable_tuning: bool    = field(default_factory=lambda: _env_bool("ENABLE_TUNING", True))
    n_trials: int          = field(default_factory=lambda: _env_int("N_TRIALS", 30))
    tune_subjects: List[str] | None = None
    tune_fail_fast: bool   = False
    tune_max_epochs: int   = field(default_factory=lambda: _env_int("TUNE_MAX_EPOCHS", 50))
    tuning_subject_id: str = field(default_factory=lambda: _env_str("TUNING_SUBJECT_ID", "sub-014"))

    # ── Output / checkpointing ────────────────────────────────────────────────
    output_root: str       = field(default_factory=lambda: _env_str("OUTPUT_ROOT", "reports_rope_transformers_convpatch"))
    models_root: str       = "output/models"
    save_model_every: int  = field(default_factory=lambda: _env_int("SAVE_MODEL_EVERY_EPOCHS", 20))
    continue_on_error: bool = True

    # ── Split sizes (fixed — do not change) ───────────────────────────────────
    val_size: float        = 0.1
    test_size: float       = 0.1
    split_seed: int        = 42

    # ── Cross-Validation ──────────────────────────────────────────────────────
    cv_enabled: bool       = field(default_factory=lambda: _env_bool("CV_ENABLED", False))
    cv_k_subjects: int     = field(default_factory=lambda: _env_int("CV_K_SUBJECTS", 5))

    # ── Hierarchical Classification ───────────────────────────────────────────
    hierarchical: bool     = field(default_factory=lambda: _env_bool("HIERARCHICAL", True))

    # ── Band-Power Fusion ─────────────────────────────────────────────────────
    use_band_power_fusion: bool = field(default_factory=lambda: _env_bool("USE_BAND_POWER_FUSION", False))

    # ── EMA (Exponential Moving Average) ──────────────────────────────────────
    use_ema: bool          = field(default_factory=lambda: _env_bool("USE_EMA", True))
    ema_decay: float       = field(default_factory=lambda: _env_float("EMA_DECAY", 0.999))

    # ── DataLoader ────────────────────────────────────────────────────────────
    num_workers: int       = field(default_factory=lambda: _env_int("NUM_WORKERS", 0))
    pin_memory: bool       = True


# ── Helper functions ──────────────────────────────────────────────────────────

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


def candidate_derivative_dirs() -> List[Path]:
    cwd = Path.cwd().resolve()
    candidates: List[Path] = []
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


def _select_best_candidate(existing: Path, candidate: Path, preferred_sampling_rate: int) -> Path:
    def flags(p: Path) -> Tuple[bool, bool]:
        name = p.name.lower()
        return ("eeg200hz" in name or "eeg90hz" in name), (f"eeg{preferred_sampling_rate}hz" in name)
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

    for base_dir in candidate_derivative_dirs():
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
            else:
                subject_files[sid] = _select_best_candidate(
                    subject_files[sid], f, config.preferred_sampling_rate_hz
                )
        if len(subject_files) >= len(target_subjects):
            break

    selected = [subject_files[sid] for sid in sorted(subject_files.keys())]
    if not selected:
        fallback = Path(config.mat_path)
        if not fallback.is_absolute():
            for base_dir in candidate_derivative_dirs():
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
    subject_id, sampling_rate = infer_subject_id_and_sampling_rate(mat_path, cfg.preferred_sampling_rate_hz)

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
    date_prefix = cfg.run_tag[:8]
    return Path(cfg.models_root) / cfg.model_name / date_prefix


def update_env_with_tuned_params(best_params: Dict[str, float]) -> None:
    """Persiste os melhores params do Optuna de volta no .env."""
    from dotenv import dotenv_values
    env = {k: v for k, v in dotenv_values(_ENV_PATH).items() if v is not None}
    env["LEARNING_RATE"] = str(best_params.get("learning_rate", env.get("LEARNING_RATE", "")))
    env["DROPOUT"] = str(best_params.get("dropout", env.get("DROPOUT", "")))
    env["WEIGHT_DECAY"] = str(best_params.get("weight_decay", env.get("WEIGHT_DECAY", "")))
    lines = [f"{key}={value}\n" for key, value in sorted(env.items())]
    _ENV_PATH.write_text("".join(lines), encoding="utf-8")


def load_config_from_env() -> NotebookConfig:
    """Returns a fresh NotebookConfig (reads .env automatically)."""
    return NotebookConfig()
