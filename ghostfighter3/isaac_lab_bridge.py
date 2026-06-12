"""Isaac Lab export bridge for GhostFighter 3.

The core training path in this repository is the tested Torch vectorized backend.
This module exports a concrete Isaac Lab task package so the same Unitree G1 duel
specification, observation/action contract, rewards, and domain-randomization
ranges can be moved to an Isaac Lab installation for GPU PhysX training.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import importlib.util
import json
import textwrap
from typing import Any

from .constants import N_JOINTS, JOINT_NAMES
from .domain_randomization import DomainRandomizationConfig, describe_domain_config
from .vectorized_backend import SELFPLAY_ROLES


@dataclass
class IsaacLabExportConfig:
    task_name: str = "GhostFighterG1Duel"
    num_envs: int = 4096
    episode_length_s: float = 8.0
    sim_dt: float = 0.005
    decimation: int = 4
    action_scale: float = 1.0
    curriculum: bool = True
    notes: str = "Exported from GhostFighter 3 self-play pipeline."


def isaac_lab_available() -> bool:
    """Return True when Isaac Lab appears importable in the current Python env."""
    try:
        if importlib.util.find_spec("isaaclab") is not None:
            return True
    except ModuleNotFoundError:
        pass
    try:
        return importlib.util.find_spec("omni.isaac.lab") is not None
    except ModuleNotFoundError:
        return False


def _py_literal(obj: Any) -> str:
    return repr(obj)


def write_isaac_lab_export(
    out_dir: str | Path,
    duel_mjcf_path: str | Path,
    domain_cfg: DomainRandomizationConfig | None = None,
    cfg: IsaacLabExportConfig | None = None,
) -> dict[str, str | bool]:
    """Write an Isaac Lab task package and launch notes.

    The generated task intentionally keeps no dependency on this repository at
    runtime except the MJCF file path and exported JSON config.  It is a real
    task skeleton for Isaac Lab users to place inside an Isaac Lab extension,
    with observation/action/reward/randomization contracts matching the tested
    vectorized backend.
    """
    cfg = cfg or IsaacLabExportConfig()
    domain_cfg = domain_cfg or DomainRandomizationConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pkg = out / "ghostfighter3_isaac_lab_task"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("from .g1_duel_env_cfg import *\n", encoding="utf-8")

    metadata = {
        "task_name": cfg.task_name,
        "num_envs": cfg.num_envs,
        "episode_length_s": cfg.episode_length_s,
        "sim_dt": cfg.sim_dt,
        "decimation": cfg.decimation,
        "action_dim_per_robot": N_JOINTS,
        "total_action_dim_duel": 2 * N_JOINTS,
        "joint_names": list(JOINT_NAMES),
        "roles": list(SELFPLAY_ROLES),
        "duel_mjcf_path": str(Path(duel_mjcf_path).resolve()),
        "domain_randomization": describe_domain_config(domain_cfg),
        "isaac_lab_available_here": isaac_lab_available(),
    }
    meta_path = out / "isaac_lab_export_manifest.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    cfg_py = f'''\
"""Isaac Lab task config exported by GhostFighter 3.

Place this package on PYTHONPATH inside an Isaac Lab/Isaac Sim environment.
The config maps GhostFighter's Unitree G1 raw-torque duel contract to a
manager-based RL task.  Reward and event functions below are intentionally
plain functions so they can be moved into an Isaac Lab extension without
rewriting the learning code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch

TASK_NAME = {cfg.task_name!r}
DUEL_MJCF_PATH = Path({str(Path(duel_mjcf_path).resolve())!r})
NUM_ENVS = {int(cfg.num_envs)}
EPISODE_LENGTH_S = {float(cfg.episode_length_s)}
SIM_DT = {float(cfg.sim_dt)}
DECIMATION = {int(cfg.decimation)}
ACTION_DIM_PER_ROBOT = {N_JOINTS}
TOTAL_ACTION_DIM = {2 * N_JOINTS}
JOINT_NAMES = {_py_literal(list(JOINT_NAMES))}
DOMAIN_RANDOMIZATION = {_py_literal(asdict(domain_cfg))}


@dataclass
class GhostFighterIsaacTaskSpec:
    task_name: str = TASK_NAME
    mjcf_path: str = str(DUEL_MJCF_PATH)
    num_envs: int = NUM_ENVS
    episode_length_s: float = EPISODE_LENGTH_S
    sim_dt: float = SIM_DT
    decimation: int = DECIMATION
    action_dim_per_robot: int = ACTION_DIM_PER_ROBOT
    total_action_dim: int = TOTAL_ACTION_DIM
    observation_terms: tuple[str, ...] = (
        "joint_position_normalized",
        "joint_velocity_scaled",
        "opponent_joint_position_normalized",
        "opponent_joint_velocity_scaled",
        "root_pose",
        "root_velocity",
        "opponent_relative_pose",
        "health_and_contacts",
        "ring_margin",
    )
    action_contract: str = "normalized residual raw torque; clamp to [-1, 1], scale by actuator effort, then apply shield/limits"


def compute_rewards(state: dict[str, torch.Tensor], role: str = "striker") -> torch.Tensor:
    """Reward contract matching GhostFighter's vectorized self-play backend."""
    damage_dealt = state.get("damage_dealt", torch.zeros_like(state["upright"]))
    damage_taken = state.get("damage_taken", torch.zeros_like(state["upright"]))
    fell = state.get("fell", torch.zeros_like(state["upright"], dtype=torch.bool)).float()
    other_fell = state.get("other_fell", torch.zeros_like(state["upright"], dtype=torch.bool)).float()
    health_adv = state.get("health_self", 100.0) - state.get("health_other", 100.0)
    base = 0.07 * damage_dealt - 0.08 * damage_taken + 0.0025 * health_adv - 1.35 * fell + 1.25 * other_fell + 0.012
    dist = state.get("opponent_distance", torch.ones_like(base))
    upright = state.get("upright", torch.ones_like(base))
    speed = state.get("xy_speed", torch.zeros_like(base))
    ring_margin = state.get("ring_margin", torch.ones_like(base))
    if role == "striker":
        return base + 0.10 * damage_dealt - 0.02 * torch.clamp(dist - 0.9, min=0.0) + 0.03 * torch.clamp(0.75 - dist, min=0.0)
    if role == "defender":
        return base - 0.16 * damage_taken + 0.05 * torch.clamp(dist - 0.55, 0.0, 0.8) + 0.06 * upright
    if role == "stabilizer":
        return base + 0.16 * upright - 0.03 * speed - 0.18 * fell
    if role == "evasive_mover":
        return base - 0.10 * damage_taken + 0.07 * state.get("lateral_speed", speed * 0.0) + 0.04 * torch.clamp(ring_margin, 0.0, 0.25)
    if role == "recovery_specialist":
        return base + 0.28 * torch.clamp(upright - 0.62, min=0.0) - 0.12 * fell
    return base


def domain_randomization_events() -> dict:
    """Ranges to register as Isaac Lab randomization/event terms."""
    return DOMAIN_RANDOMIZATION


# Isaac Lab integration note:
# In an Isaac Lab extension, create a ManagerBasedRLEnvCfg using this spec,
# import the two-G1 MJCF as the articulation asset, attach one raw-torque action
# term per G1 articulation, register compute_rewards via reward terms, and map
# DOMAIN_RANDOMIZATION into event terms for mass/inertia/friction/actuator/noise.
# The tested repository backend remains the drop-in fallback when Isaac Lab is
# not installed.
'''
    cfg_path = pkg / "g1_duel_env_cfg.py"
    cfg_path.write_text(cfg_py, encoding="utf-8")

    launcher = f'''\
# GhostFighter 3 Isaac Lab export

This folder contains a concrete task contract for running GhostFighter 3 in an
Isaac Lab installation. Isaac Lab is not a lightweight pip dependency, so the
main repository keeps the tested Torch vectorized backend as the default.

Files:

- `ghostfighter3_isaac_lab_task/g1_duel_env_cfg.py`: task constants, reward contract, action/observation contract, and domain-randomization ranges.
- `isaac_lab_export_manifest.json`: generated paths and metadata.

Suggested run pattern inside an Isaac Lab environment:

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
python -c "from ghostfighter3_isaac_lab_task.g1_duel_env_cfg import GhostFighterIsaacTaskSpec; print(GhostFighterIsaacTaskSpec())"
```

Then register the task in your Isaac Lab extension and launch with your chosen RL backend, for example rsl_rl or skrl. The policy checkpoint can be copied back into GhostFighter 3 and validated in MuJoCo with:

```bash
python -m ghostfighter3.cli eval-selfplay --out runs/gf3_selfplay --policy runs/gf3_selfplay/models/selfplay_best.pt --stress
```
'''
    readme_path = out / "README_ISAAC_LAB_EXPORT.md"
    readme_path.write_text(launcher, encoding="utf-8")

    return {
        "package_dir": str(pkg),
        "config_py": str(cfg_path),
        "manifest": str(meta_path),
        "readme": str(readme_path),
        "isaac_lab_available_here": isaac_lab_available(),
    }


def write_isaac_lab_bridge(out_dir: str | Path, domain_cfg: DomainRandomizationConfig | None = None, source_xml: str | Path | None = None) -> dict[str, str | bool]:
    """Compatibility wrapper used by the CLI and tests.

    It writes the Isaac Lab export under generated/isaac_lab_bridge and accepts
    an optional source path. When no duel MJCF exists yet, the source path is
    recorded so users still get a concrete bridge package.
    """
    root = Path(out_dir)
    duel = Path(source_xml) if source_xml is not None else root / "generated" / "g1_duel_primitive.xml"
    export = write_isaac_lab_export(root / "generated" / "isaac_lab_bridge", duel, domain_cfg=domain_cfg)
    # Present stable key names for downstream code.
    export["task_skeleton"] = export.get("config_py", "")
    return export


def write_rollout_scale_presets(out_dir: str | Path) -> Path:
    presets = {
        "cpu_reference": {
            "num_envs": 64,
            "horizon": 32,
            "target_steps": 20_000,
            "purpose": "fast local validation and CI smoke run",
        },
        "million_step_gpu": {
            "num_envs": 2048,
            "horizon": 64,
            "target_steps": 1_000_000,
            "purpose": "first non-demo self-play training scale",
        },
        "ten_million_gpu": {
            "num_envs": 4096,
            "horizon": 96,
            "target_steps": 10_000_000,
            "purpose": "serious population ranking and domain randomization ablation",
        },
        "hundred_million_gpu_cluster": {
            "num_envs": 8192,
            "horizon": 128,
            "target_steps": 100_000_000,
            "purpose": "research-scale autonomous combat training run",
        },
        "command_template": "python -m ghostfighter3.cli selfplay --out runs/selfplay --num-envs <N> --horizon <H> --target-steps <STEPS> --ppo-epochs 4 --device cuda",
    }
    path = Path(out_dir) / "generated" / "rollout_scale_presets.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(presets, indent=2), encoding="utf-8")
    return path
