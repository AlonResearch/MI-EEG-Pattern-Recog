from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from dotenv import dotenv_values

from .eeg_transformer_config import NotebookConfig

ENV_PATH = Path(__file__).with_name(".env")


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _parse_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def load_raw_env() -> Dict[str, str]:
    if not ENV_PATH.exists():
        return {}
    return {k: v for k, v in dotenv_values(ENV_PATH).items() if v is not None}


def load_config_from_env() -> NotebookConfig:
    env = load_raw_env()

    cfg_kwargs: Dict[str, Any] = {}

    if "MODEL_NAME" in env:
        cfg_kwargs["model_name"] = env["MODEL_NAME"]
    if "EPOCHS" in env:
        cfg_kwargs["epochs"] = _parse_int(env.get("EPOCHS"), NotebookConfig().epochs)
    if "BATCH_SIZE" in env:
        cfg_kwargs["batch_size"] = _parse_int(
            env.get("BATCH_SIZE"),
            NotebookConfig().batch_size,
        )
    if "LEARNING_RATE" in env:
        cfg_kwargs["learning_rate"] = _parse_float(
            env.get("LEARNING_RATE"),
            NotebookConfig().learning_rate,
        )
    if "DROPOUT" in env:
        cfg_kwargs["dropout"] = _parse_float(
            env.get("DROPOUT"),
            NotebookConfig().dropout,
        )
    if "WEIGHT_DECAY" in env:
        cfg_kwargs["weight_decay"] = _parse_float(
            env.get("WEIGHT_DECAY"),
            NotebookConfig().weight_decay,
        )

    if "ENABLE_TUNING" in env:
        cfg_kwargs["enable_tuning"] = _parse_bool(
            env.get("ENABLE_TUNING"),
            NotebookConfig().enable_tuning,
        )
    if "N_TRIALS" in env:
        cfg_kwargs["n_trials"] = _parse_int(
            env.get("N_TRIALS"),
            NotebookConfig().n_trials,
        )

    if "SUBJECT_MODE" in env:
        cfg_kwargs["subject_mode"] = env["SUBJECT_MODE"]
    if "SUBJECT_START" in env:
        cfg_kwargs["subject_start"] = _parse_int(
            env.get("SUBJECT_START"),
            NotebookConfig().subject_start,
        )
    if "SUBJECT_END" in env:
        cfg_kwargs["subject_end"] = _parse_int(
            env.get("SUBJECT_END"),
            NotebookConfig().subject_end,
        )
    if "PREFERRED_SAMPLING_RATE_HZ" in env:
        cfg_kwargs["preferred_sampling_rate_hz"] = _parse_int(
            env.get("PREFERRED_SAMPLING_RATE_HZ"),
            NotebookConfig().preferred_sampling_rate_hz,
        )

    if "REST_PERCENTAGE" in env:
        cfg_kwargs["rest_percentage"] = _parse_float(
            env.get("REST_PERCENTAGE"),
            NotebookConfig().rest_percentage,
        )

    if "VIEWER_PORT" in env:
        cfg_kwargs["viewer_port"] = _parse_int(
            env.get("VIEWER_PORT"),
            getattr(NotebookConfig(), "viewer_port", 8765),
        )

    # Transformer architecture
    if "D_MODEL" in env:
        cfg_kwargs["d_model"] = _parse_int(
            env.get("D_MODEL"),
            NotebookConfig().d_model,
        )
    if "NHEAD" in env:
        cfg_kwargs["nhead"] = _parse_int(
            env.get("NHEAD"),
            NotebookConfig().nhead,
        )
    if "NUM_LAYERS" in env:
        cfg_kwargs["num_layers"] = _parse_int(
            env.get("NUM_LAYERS"),
            NotebookConfig().num_layers,
        )
    if "DIM_FEEDFORWARD" in env:
        cfg_kwargs["dim_feedforward"] = _parse_int(
            env.get("DIM_FEEDFORWARD"),
            NotebookConfig().dim_feedforward,
        )

    # Context length e canais
    if "CONTEXT_LENGTH" in env:
        cfg_kwargs["length"] = _parse_int(
            env.get("CONTEXT_LENGTH"),
            NotebookConfig().length,
        )
    if "CHANNELS" in env:
        cfg_kwargs["channels"] = _parse_int(
            env.get("CHANNELS"),
            NotebookConfig().channels,
        )

    # Loss / regularização
    if "LABEL_SMOOTHING" in env:
        cfg_kwargs["label_smoothing"] = _parse_float(
            env.get("LABEL_SMOOTHING"),
            NotebookConfig().label_smoothing,
        )
    if "CLIP_NORM" in env:
        cfg_kwargs["clip_norm"] = _parse_float(
            env.get("CLIP_NORM"),
            NotebookConfig().clip_norm,
        )

    # Early stopping
    if "EARLY_STOP_PATIENCE" in env:
        cfg_kwargs["early_stop_patience"] = _parse_int(
            env.get("EARLY_STOP_PATIENCE"),
            NotebookConfig().early_stop_patience,
        )
    if "EARLY_STOP_MIN_DELTA" in env:
        cfg_kwargs["early_stop_min_delta"] = _parse_float(
            env.get("EARLY_STOP_MIN_DELTA"),
            NotebookConfig().early_stop_min_delta,
        )

    # Tuning extra
    if "TUNING_SUBJECT_ID" in env:
        cfg_kwargs["tuning_subject_id"] = env["TUNING_SUBJECT_ID"]
    if "TUNE_MAX_EPOCHS" in env:
        cfg_kwargs["tune_max_epochs"] = _parse_int(
            env.get("TUNE_MAX_EPOCHS"),
            NotebookConfig().tune_max_epochs,
        )

    # Checkpoint frequency
    if "SAVE_MODEL_EVERY_EPOCHS" in env:
        cfg_kwargs["save_model_every"] = _parse_int(
            env.get("SAVE_MODEL_EVERY_EPOCHS"),
            NotebookConfig().save_model_every,
        )

    # AMP (BF16)
    if "USE_AMP" in env:
        cfg_kwargs["use_amp"] = _parse_bool(
            env.get("USE_AMP"),
            NotebookConfig().use_amp,
        )

    # FP8 / Transformer Engine
    if "USE_FP8" in env:
        cfg_kwargs["use_fp8"] = _parse_bool(
            env.get("USE_FP8"),
            NotebookConfig().use_fp8,
        )
    if "FP8_AMAX_HISTORY_LEN" in env:
        cfg_kwargs["fp8_amax_history_len"] = _parse_int(
            env.get("FP8_AMAX_HISTORY_LEN"),
            NotebookConfig().fp8_amax_history_len,
        )
    if "FP8_FORMAT" in env:
        cfg_kwargs["fp8_format"] = env["FP8_FORMAT"]
    if "FP8_DURING_TUNING" in env:
        cfg_kwargs["fp8_during_tuning"] = _parse_bool(
            env.get("FP8_DURING_TUNING"),
            NotebookConfig().fp8_during_tuning,
        )

    base_cfg = NotebookConfig()
    merged = {**base_cfg.__dict__, **cfg_kwargs}
    return NotebookConfig(**merged)


def update_env_with_tuned_params(best_params: Dict[str, float]) -> None:
    env = load_raw_env()
    env["LEARNING_RATE"] = str(best_params.get("learning_rate", env.get("LEARNING_RATE", "")))
    env["DROPOUT"] = str(best_params.get("dropout", env.get("DROPOUT", "")))
    env["WEIGHT_DECAY"] = str(best_params.get("weight_decay", env.get("WEIGHT_DECAY", "")))

    lines = [f"{key}={value}\n" for key, value in sorted(env.items())]
    ENV_PATH.write_text("".join(lines), encoding="utf-8")

