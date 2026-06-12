"""Reports for GhostFighter 3 runs."""
from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt


def make_dashboard(tables: dict[str, pd.DataFrame], out_path: str | Path) -> Path:
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(tables)
    mean_return = [float(tables[n]['return'].mean()) for n in names]
    fall_rate = [float(tables[n]['red_fell'].mean()) for n in names]
    red_health = [float(tables[n]['red_health'].mean()) for n in names]
    blue_health = [float(tables[n]['blue_health'].mean()) for n in names]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0,0].bar(names, mean_return); axes[0,0].set_title('Mean return'); axes[0,0].tick_params(axis='x', rotation=30)
    axes[0,1].bar(names, fall_rate); axes[0,1].set_title('Red fall rate'); axes[0,1].set_ylim(0, 1); axes[0,1].tick_params(axis='x', rotation=30)
    axes[1,0].bar(names, red_health); axes[1,0].set_title('Mean red health'); axes[1,0].set_ylim(0, 105); axes[1,0].tick_params(axis='x', rotation=30)
    axes[1,1].bar(names, blue_health); axes[1,1].set_title('Mean blue health'); axes[1,1].set_ylim(0, 105); axes[1,1].tick_params(axis='x', rotation=30)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def write_run_card(out_dir: str | Path, dataset_stats: dict, train_metrics: dict, summaries: dict, render_metrics: dict, model_manifest: dict | None = None) -> Path:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    text = ['# GhostFighter 3 Reference Run', '', '## Model', '', 'Real-structure Unitree G1 29-DoF duel model generated from the bundled Unitree MJCF.', '']
    if model_manifest:
        text += [f"- Source model: `{model_manifest.get('model_name', 'unknown')}`", f"- DoF: `{model_manifest.get('dof', 'unknown')}`", f"- MJCF inertial mass: `{model_manifest.get('total_inertial_mass_kg_from_mjcf', 'unknown')}` kg", '']
    text += ['## Dataset', '', '```json', json.dumps(dataset_stats, indent=2), '```', '', '## Training', '', '```json', json.dumps(train_metrics, indent=2), '```', '', '## Evaluation', '', '```json', json.dumps(summaries, indent=2), '```', '', '## Render', '', '```json', json.dumps(render_metrics, indent=2), '```', '', 'Boundary: this is a MuJoCo research stack and deployment shell, not a certified hardware controller. Physical use still requires system identification, hardware-in-the-loop tests, independent E-stop, thermal/current calibration, and supervised low-torque dry-runs.']
    path = out_dir / 'RUN_CARD.md'
    path.write_text('\n'.join(text), encoding='utf-8')
    return path
