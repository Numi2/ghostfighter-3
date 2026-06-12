"""Scenario curriculum and adversarial stress generation for G1 combat."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class Scenario:
    name: str
    style: str
    opponent_style: str
    start_distance: float
    red_damage_fraction: float
    blue_damage_fraction: float
    root_push: tuple[float, float]
    boundary_bias: float
    notes: str = ""


class CombatCurriculum:
    STYLES = ["pressure", "counter", "evasive", "bully"]

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def sample(self, level: float = 0.5) -> Scenario:
        level = float(np.clip(level, 0.0, 1.0))
        style = self.rng.choice(self.STYLES)
        opponent = self.rng.choice(self.STYLES)
        dist = float(self.rng.uniform(0.75, 1.65 - 0.35 * level))
        dmg = float(self.rng.uniform(0.0, 0.35 * level))
        opp_dmg = float(self.rng.uniform(0.0, 0.18 * level))
        push_mag = float(self.rng.uniform(0.0, 0.8 * level))
        angle = float(self.rng.uniform(-np.pi, np.pi))
        boundary = float(self.rng.uniform(0.0, 0.7 * level))
        name = f"L{level:.2f}_{style}_vs_{opponent}_d{dist:.2f}"
        return Scenario(name, str(style), str(opponent), dist, dmg, opp_dmg, (push_mag * np.cos(angle), push_mag * np.sin(angle)), boundary)

    def grid(self) -> list[Scenario]:
        out: list[Scenario] = []
        for level in [0.0, 0.25, 0.5, 0.75, 1.0]:
            for style in self.STYLES:
                out.append(Scenario(
                    name=f"grid_L{level:.2f}_{style}",
                    style=style,
                    opponent_style="counter" if style != "counter" else "pressure",
                    start_distance=1.2 - 0.25 * level,
                    red_damage_fraction=0.25 * level,
                    blue_damage_fraction=0.10 * level,
                    root_push=(0.45 * level, 0.0),
                    boundary_bias=0.55 * level,
                ))
        return out
