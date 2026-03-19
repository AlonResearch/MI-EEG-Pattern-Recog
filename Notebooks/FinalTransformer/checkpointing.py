from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import torch


def checkpoints_dir(run_dir: Path) -> Path:
    d = run_dir / "checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_checkpoint(
    run_dir: Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    history: Dict[str, Any],
    metrics: Dict[str, Any],
) -> None:
    """
    Salva um único conjunto de arquivos de checkpoint, sobrescrevendo o anterior.

    Isso evita lotar o disco com dezenas de checkpoints por execução.
    """
    ckpt_dir = checkpoints_dir(run_dir)

    state_path = ckpt_dir / "last_state.pth"
    opt_path = ckpt_dir / "last_optimizer.pth"
    hist_path = ckpt_dir / "last_history.json"
    met_path = ckpt_dir / "last_metrics.json"

    payload_metrics = dict(metrics)
    payload_metrics["epoch"] = int(epoch)

    torch.save(model.state_dict(), state_path)
    torch.save(optimizer.state_dict(), opt_path)
    hist_path.write_text(json.dumps(history), encoding="utf-8")
    met_path.write_text(json.dumps(payload_metrics), encoding="utf-8")


def load_last_checkpoint(run_dir: Path) -> Tuple[int, Dict[str, Any], Dict[str, Any], Dict, Dict]:
    ckpt_dir = checkpoints_dir(run_dir)

    state_path = ckpt_dir / "last_state.pth"
    opt_path = ckpt_dir / "last_optimizer.pth"
    hist_path = ckpt_dir / "last_history.json"
    met_path = ckpt_dir / "last_metrics.json"

    if not state_path.exists():
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")

    model_state = torch.load(state_path, map_location="cpu")
    opt_state = torch.load(opt_path, map_location="cpu") if opt_path.exists() else {}
    history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else {}
    metrics = json.loads(met_path.read_text(encoding="utf-8")) if met_path.exists() else {}

    epoch = int(metrics.get("epoch", 0))

    return epoch, model_state, opt_state, history, metrics

