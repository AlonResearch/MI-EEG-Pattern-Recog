from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, send_from_directory
import logging

from .live_metrics_store import read_live_metrics


def create_app(output_dir: Path) -> Flask:
    app = Flask(__name__, static_folder=None)
    # Silence Flask / Werkzeug request logs to avoid console spam
    log = logging.getLogger("werkzeug")
    log.setLevel(logging.ERROR)
    app.logger.setLevel(logging.ERROR)

    @app.get("/metrics")
    def metrics() -> Any:  # type: ignore[override]
        data: Dict[str, Any] = read_live_metrics(output_dir)
        return jsonify(data)

    @app.get("/")
    def index() -> Any:  # type: ignore[override]
        html_path = Path(__file__).with_name("viewer.html")
        return send_from_directory(html_path.parent, html_path.name)

    return app


def start_viewer_thread(output_dir: Path, port: int = 8765) -> threading.Thread:
    app = create_app(output_dir)

    def _run() -> None:
        app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


__all__ = ["start_viewer_thread"]

