from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np


RUN_DIR = Path(__file__).resolve().parent
METRICS_CSV = RUN_DIR / "metrics_subject_level.csv"
MODEL_NAME = RUN_DIR.parent.name
RUN_NAME = RUN_DIR.name
OUT_FIG = RUN_DIR / f"fig_subject_accuracy_ranked_{MODEL_NAME}_{RUN_NAME}.png"

if not METRICS_CSV.exists():
    raise FileNotFoundError(f"Missing metrics file: {METRICS_CSV}")

rows = []
with METRICS_CSV.open("r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    for r in reader:
        if r.get("status", "success") != "success":
            continue
        rows.append((r["subject_id"], float(r["overall_accuracy"]) * 100.0))

if not rows:
    raise RuntimeError("No successful subject rows found in metrics CSV.")

rows.sort(key=lambda x: x[1], reverse=True)
subjects = [x[0] for x in rows]
accs = [x[1] for x in rows]
colors = ["#31c56f" if a >= 80.0 else "#f39c12" for a in accs]

fig_h = max(8, 0.38 * len(subjects) + 1.8)
fig, ax = plt.subplots(figsize=(9, fig_h), dpi=120)
fig.patch.set_facecolor("#d9d9d9")
ax.set_facecolor("#d9d9d9")

bars = ax.barh(subjects, accs, color=colors, edgecolor="#2a2a2a", linewidth=1.0)
ax.invert_yaxis()

for bar, val in zip(bars, accs):
    ax.text(
        min(val + 0.8, 99.2),
        bar.get_y() + bar.get_height() / 2,
        f"{val:.1f}%",
        va="center",
        ha="left",
        fontsize=9,
        color="#1f1f1f",
    )

ax.axvline(100.0 / 3.0, color="#ff6f61", linestyle=":", linewidth=1.4, alpha=0.9)
ax.axvline(50.0, color="#7f7f7f", linestyle="--", linewidth=1.2, alpha=0.8)
ax.set_xlim(0, 100)
ax.grid(axis="x", linestyle="-", alpha=0.2)
ax.set_xlabel("Overall Accuracy (%)", fontsize=10, fontweight="bold")
ax.set_title(
    "Classification Accuracy by Subject (Ranked)\n"
    f"{MODEL_NAME} - Run: {RUN_NAME}",
    fontsize=13,
    fontweight="bold",
)

for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
fig.savefig(OUT_FIG, dpi=180, bbox_inches="tight")
plt.close(fig)

print(OUT_FIG)
print(
    f"Subjects plotted: {len(subjects)} | "
    f"max={max(accs):.1f}% min={min(accs):.1f}% mean={np.mean(accs):.1f}%"
)
