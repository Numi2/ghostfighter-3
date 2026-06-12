"""Compatibility data API."""
from __future__ import annotations
from pathlib import Path
from .dataset import generate_teacher_dataset, CombatDataset


def generate_dataset(env, path: str | Path, episodes: int = 4, steps: int = 40, seed: int = 0):
    ds = generate_teacher_dataset(episodes=episodes, steps=steps, seed=seed, arena=env.arena, model_path=env.model_path)
    ds.save(path)
    return Path(path)
