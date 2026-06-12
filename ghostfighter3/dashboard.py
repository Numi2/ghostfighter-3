from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt


def make_dashboard(summary: dict, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(summary.keys())
    fall_red = [summary[k].get("red_fall_rate", 0.0) for k in labels]
    fall_blue = [summary[k].get("blue_fall_rate", 0.0) for k in labels]
    scores = [summary[k].get("avg_red_score", 0.0) + summary[k].get("avg_blue_score", 0.0) for k in labels]
    events = [summary[k].get("avg_events", 0.0) for k in labels]
    fig = plt.figure(figsize=(11, 8))
    ax1 = fig.add_subplot(2, 2, 1)
    x = np.arange(len(labels))
    ax1.bar(x - 0.18, fall_red, width=0.36, label="red")
    ax1.bar(x + 0.18, fall_blue, width=0.36, label="blue")
    ax1.set_title("Fall rate")
    ax1.set_ylim(0, 1.05)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.legend()
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.bar(x, scores)
    ax2.set_title("Average combined damage score")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.bar(x, events)
    ax3.set_title("Average detected combat events")
    ax3.set_xticks(x); ax3.set_xticklabels(labels, rotation=20, ha="right")
    ax4 = fig.add_subplot(2, 2, 4)
    text = json.dumps(summary, indent=2)
    ax4.axis("off")
    ax4.text(0.0, 1.0, text[:1600], family="monospace", va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path
