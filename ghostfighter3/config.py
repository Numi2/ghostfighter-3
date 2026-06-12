from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = PROJECT_ROOT / "assets" / "unitree_g1"
SOURCE_G1_XML = ASSET_ROOT / "g1_29dof_rev_1_0.xml"
UNITREE_LICENSE = ASSET_ROOT / "LICENSE.unitree_ros.txt"

@dataclass(frozen=True)
class ArenaConfig:
    timestep: float = 0.002
    frame_skip: int = 5
    half_extent: float = 1.45
    red_spawn: tuple[float, float, float] = (-0.38, -0.07, 0.825)
    blue_spawn: tuple[float, float, float] = (0.38, 0.07, 0.825)
    max_steps: int = 120

@dataclass(frozen=True)
class TrainConfig:
    hidden: int = 192
    batch_size: int = 256
    learning_rate: float = 3e-4
    epochs: int = 4
    seed: int = 3
