from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List, Optional

import optuna
import flask
from flask import Flask, render_template_string, request, jsonify

# Optuna visualization requires plotly
try:
    import plotly
    import optuna.visualization as vis
    HAS_VIS = True
except ImportError:
    HAS_VIS = False

app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Optuna Study Viewer</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body { font-family: 'Inter', sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }
        .container { max-width: 1200px; margin: 0 auto; }
        header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 10px; margin-bottom: 20px; }
        .card { background: #1e293b; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1); }
        h1, h2 { margin: 0; color: #38bdf8; }
        .plot-container { height: 500px; width: 100%; }
        .path-info { font-size: 0.9em; font-family: monospace; color: #94a3b8; }
        .error-msg { color: #ef4444; background: #450a0a; border: 1px solid #991b1b; padding: 10px; border-radius: 4px; margin-bottom: 20px; }
        .refresh-btn { background: #0ea5e9; color: white; border: none; padding: 8px 16px; border-radius: 4px; cursor: pointer; font-weight: bold; }
        .refresh-btn:hover { background: #0284c7; }
        .no-data { text-align: center; padding: 50px; color: #94a3b8; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div>
                <h1>Optuna Dashboard</h1>
                <div class="path-info">Study path: {{ path }}</div>
            </div>
            <button class="refresh-btn" onclick="location.reload()">Refresh Data</button>
        </header>

        {% if error %}
        <div class="error-msg">
            <b>Error:</b> {{ error }}
        </div>
        {% endif %}

        {% if not has_vis %}
        <div class="card">
            <h2 style="color: #ef4444;">Dependency Error</h2>
            <p>Please install plotly to enable visualizations: <code>pip install plotly</code></p>
        </div>
        {% elif not has_data %}
        <div class="card no-data">
            <h2>No Optuna Study Found</h2>
            <p>No trials found yet or <code>optuna_study.db</code> is empty/missing.</p>
        </div>
        {% else %}
        <div class="card">
            <h2>Optimization History</h2>
            <div id="plot-history" class="plot-container">{{ plot_history | safe }}</div>
        </div>
        <div class="card">
            <h2>Param Importances</h2>
            <div id="plot-importance" class="plot-container">{{ plot_importance | safe }}</div>
        </div>
        <div class="card">
            <h2>Parallel Coordinate</h2>
            <div id="plot-parallel" class="plot-container">{{ plot_parallel | safe }}</div>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

def get_study(path: Path) -> Tuple[Optional[optuna.Study], Optional[str]]:
    db_path = path / "optuna_study.db"
    db_path = db_path.resolve()
    if not db_path.exists():
        return None, f"File not found: {db_path}"
    try:
        # SQLite storage URI for absolute paths should have 4 slashes: sqlite:////absolute/path
        storage = f"sqlite:///{db_path}"
        summaries = optuna.get_all_study_summaries(storage=storage)
        if not summaries:
            # Fallback to 4 slashes if 3 failed (common on some Optuna/Linux setups)
            storage = f"sqlite:////{db_path}"
            summaries = optuna.get_all_study_summaries(storage=storage)
            if not summaries:
                return None, "No study summaries found in the database. Trials might not have started correctly."
        
        study = optuna.load_study(study_name=summaries[0].study_name, storage=storage)
        return study, None
    except Exception as e:
        return None, f"SQLite Error: {str(e)}"

@app.route("/")
def index():
    study_path = Path(app.config['STUDY_PATH'])
    study, error = get_study(study_path)
    
    context = {
        "path": str(study_path),
        "has_vis": HAS_VIS,
        "has_data": study is not None and len(study.trials) > 0,
        "error": error
    }
    
    if study and HAS_VIS and len(study.trials) > 0:
        try:
            fig_history = vis.plot_optimization_history(study)
            fig_importance = vis.plot_param_importances(study)
            fig_parallel = vis.plot_parallel_coordinate(study)
            
            # Use Plotly's to_html for embedding
            context["plot_history"] = fig_history.to_html(full_html=False, include_plotlyjs=False)
            context["plot_importance"] = fig_importance.to_html(full_html=False, include_plotlyjs=False)
            context["plot_parallel"] = fig_parallel.to_html(full_html=False, include_plotlyjs=False)
        except Exception as e:
            print(f"Plotting error: {e}")
            context["has_data"] = False

    return render_template_string(HTML_TEMPLATE, **context)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True, help="Path to the directory containing optuna_study.db")
    parser.add_argument("--port", type=int, default=8080, help="Port to run the server on")
    args = parser.parse_args()

    app.config['STUDY_PATH'] = args.path
    print(f"Starting Optuna Viewer on http://127.0.0.1:{args.port}")
    print(f"Monitoring path: {args.path}")
    app.run(host="0.0.0.0", port=args.port, debug=False)
