from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def live_metrics_path(output_dir: Path) -> Path:
    return output_dir / "live_metrics.json"


def write_live_metrics(output_dir: Path, payload: Dict[str, Any]) -> None:
    path = live_metrics_path(output_dir)
    path.write_text(json.dumps(payload), encoding="utf-8")


def read_live_metrics(output_dir: Path) -> Dict[str, Any]:
    path = live_metrics_path(output_dir)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


__all__ = ["write_live_metrics", "read_live_metrics", "live_metrics_path"]

