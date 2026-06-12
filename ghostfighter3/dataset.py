"""Teacher-data generation for GhostFighter 3."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np

from .config import ArenaConfig
from .env import G1CombatEnv
from .controllers import TorqueTeacher, STYLES
from .constants import TORQUE_LIMITS, POLICY_TORQUE_SCALE
from .models import anchor_torque_from_obs_np


@dataclass
class DatasetStats:
    samples: int
    obs_dim: int
    action_dim: int
    action_abs_mean_nm: float
    action_abs_max_nm: float
    styles: dict[str, int]


class CombatDataset:
    def __init__(self, observations: np.ndarray, actions_nm: np.ndarray, style_ids: np.ndarray):
        self.observations = observations.astype(np.float32)
        self.actions_nm = actions_nm.astype(np.float32)
        self.style_ids = style_ids.astype(np.int64)

    def save(self, path: str | Path) -> Path:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, observations=self.observations, actions_nm=self.actions_nm, style_ids=self.style_ids)
        return path

    @classmethod
    def load(cls, path: str | Path) -> 'CombatDataset':
        d = np.load(path)
        return cls(d['observations'], d['actions_nm'], d['style_ids'])

    def target_normalized(self) -> np.ndarray:
        residual = self.actions_nm - anchor_torque_from_obs_np(self.observations)
        return np.clip(residual / POLICY_TORQUE_SCALE[None, :], -1.0, 1.0).astype(np.float32)

    def stats(self) -> DatasetStats:
        counts = {s: int(np.sum(self.style_ids == i)) for i, s in enumerate(STYLES)}
        return DatasetStats(
            samples=int(len(self.observations)),
            obs_dim=int(self.observations.shape[1]),
            action_dim=int(self.actions_nm.shape[1]),
            action_abs_mean_nm=float(np.mean(np.abs(self.actions_nm))),
            action_abs_max_nm=float(np.max(np.abs(self.actions_nm))),
            styles=counts,
        )

    def write_stats(self, path: str | Path) -> Path:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self.stats()), indent=2), encoding='utf-8')
        return path


def generate_teacher_dataset(episodes: int = 16, steps: int = 90, seed: int = 0, arena: ArenaConfig | None = None, model_path: str | Path | None = None) -> CombatDataset:
    arena = arena or ArenaConfig(max_steps=steps)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    style_ids: list[int] = []
    rng = np.random.default_rng(seed)
    env = G1CombatEnv(arena=arena, model_path=model_path, seed=seed)
    for ep in range(episodes):
        style_id = ep % len(STYLES)
        style = STYLES[style_id]
        opp_style = STYLES[(style_id + 1) % len(STYLES)]
        distance = float(rng.uniform(0.90, 1.30))
        obs = env.reset(distance=distance, red_style=style, blue_style=opp_style)
        teacher = TorqueTeacher(style, seed=seed + ep)
        for t in range(steps):
            tau = teacher.action(env, 'red', env.phase)
            observations.append(obs)
            actions.append(tau.astype(np.float32))
            style_ids.append(style_id)
            result = env.step(tau)
            obs = result.obs
            if result.done:
                break
    return CombatDataset(np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.float32), np.asarray(style_ids, dtype=np.int64))
