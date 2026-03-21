from __future__ import annotations

import os
# Desativa NVRTC do Transformer Engine se CUDA headers não estiverem disponíveis
os.environ.setdefault("NVTE_DISABLE_NVRTC", "1")

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np

if __package__ in (None, ""):
    # Allow running this file directly while keeping package-style imports below.
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from Notebooks.FinalTransformer.env_config import load_config_from_env, update_env_with_tuned_params
from Notebooks.FinalTransformer.eeg_transformer_config import build_config_and_snapshot, build_output_dir
from Notebooks.FinalTransformer.eeg_transformer_data import (
    load_all_subjects,
    build_run_subjects_from_loaded,
    build_mixed_dataset,
)
from Notebooks.FinalTransformer.eeg_transformer_training import (
    run_all_subjects,
    set_seed,
    train_mixed,
)
from Notebooks.FinalTransformer.live_viewer import start_viewer_thread


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EEG Transformer runner (FinalTransformer/main.py)")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "single", "subset", "tune-only", "resume", "mixed"],
        help="Execution mode: all subjects, single subject, subset, tuning only, resume, or mixed.",
    )
    parser.add_argument(
        "--subject-id",
        type=str,
        default=None,
        help="Subject id when mode=single (e.g., sub-011).",
    )
    parser.add_argument(
        "--subjects",
        type=str,
        default=None,
        help="Comma-separated subject ids when mode=subset (e.g., sub-001,sub-002).",
    )
    parser.add_argument(
        "--resume-run-tag",
        type=str,
        default=None,
        help="Run tag to resume when mode=resume.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=5,
        help="Save checkpoints and intermediate plots every N epochs.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: imprime uso de memória e limita para poucos batches.",
    )
    parser.add_argument(
        "--subject-range",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        default=None,
        help=(
            "Faixa numérica de sujeitos a usar (inclusive), "
            "por exemplo: --subject-range 1 10 -> sub-001..sub-010."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override EPOCHS do .env (ex: 300).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override BATCH_SIZE do .env (ex: 16 para economizar VRAM).",
    )
    return parser.parse_args()


def filter_run_subjects_by_ids(run_subjects: List[dict], subject_ids: List[str]) -> List[dict]:
    id_set = set(subject_ids)
    return [r for r in run_subjects if r["subject_id"] in id_set]


def main() -> None:
    args = parse_args()
    cfg = load_config_from_env()

    # Aplicar subject-range numérico, se fornecido (antes da descoberta dos arquivos)
    if args.subject_range is not None:
        start, end = args.subject_range
        cfg.subject_start = int(start)
        cfg.subject_end = int(end)

    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size

    set_seed(cfg.seed)

    cfg, selected_mat_files, config_hash, snapshot = build_config_and_snapshot(cfg)
    print(f"Using config hash: {config_hash}")

    # Prepare output directory and start live viewer server
    output_dir = build_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        start_viewer_thread(output_dir, port=cfg.viewer_port)
        print(f"Live viewer running at http://localhost:{cfg.viewer_port}/")
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: could not start live viewer: {exc}")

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

    if args.mode == "single":
        if not args.subject_id:
            raise SystemExit("--subject-id is required when --mode=single")
        run_subjects = filter_run_subjects_by_ids(run_subjects, [args.subject_id])
    elif args.mode == "subset":
        if not args.subjects:
            raise SystemExit("--subjects is required when --mode=subset")
        subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
        run_subjects = filter_run_subjects_by_ids(run_subjects, subjects)

    if not run_subjects:
        raise SystemExit("No subjects selected for this run.")

    if args.mode == "tune-only":
        # Reuse training pipeline but only perform tuning on the configured tuning_subject_id.
        tuning_subject_id = cfg.tuning_subject_id
        ref = next((r for r in run_subjects if r["subject_id"] == tuning_subject_id), None)
        if ref is None:
            raise SystemExit(
                f"Tuning subject {tuning_subject_id} not found among selected subjects."
            )
        print(f"Running tune-only mode for subject {tuning_subject_id}")
        # Minimal single-subject bundle for tuning: delegate to existing tuning logic by
        # running run_all_subjects with tuning enabled but suppressing full batch run.
        # Here we simply call run_all_subjects and then update env with the tuned params.
        run_results, tuned_params, source, output_dir = run_all_subjects(
            cfg,
            [ref],
            tuned_params_out=True,
        )
        if tuned_params:
            update_env_with_tuned_params(tuned_params)
            print("Updated .env with tuned hyperparameters.")
        return

    if args.mode == "mixed":
        X_all, y_all, subj_ids = build_mixed_dataset(
            cfg,
            loaded_data_parts,
            loaded_label_parts,
            valid_paths,
        )
        # Anexar os dados por sujeito ao cfg para validação per-subject durante o treino misto.
        # run_subjects já está filtrado por --subject-range quando usado.
        cfg.run_subjects_raw = run_subjects
        if args.subject_range is not None:
            print(
                f"Subject range {args.subject_range[0]}-{args.subject_range[1]}: "
                f"validation and test only on {len(run_subjects)} subject(s) in range."
            )
        print(
            f"Running mixed mode on {X_all.shape[0]} trials "
            f"from {len(np.unique(subj_ids))} subjects "
            f"with batch_size={cfg.batch_size}"
        )
        train_mixed(cfg, X_all, y_all, None, debug=args.debug)
    else:
        print(f"Running mode={args.mode} on {len(run_subjects)} subject(s)")
        run_all_subjects(cfg, run_subjects, tuned_params_out=True, checkpoint_every=args.checkpoint_every)


if __name__ == "__main__":
    main()

