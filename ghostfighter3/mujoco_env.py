"""Compatibility wrapper around the main MuJoCo G1 combat environment."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .env import G1CombatEnv
from .shield import TorqueSafetyShield

@dataclass
class DuelStep:
    observations: dict[str, np.ndarray]
    rewards: dict[str, float]
    done: bool
    info: dict

class MujocoG1DuelEnv(G1CombatEnv):
    def __init__(self, *args, shield: TorqueSafetyShield | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.shield = shield
        self.teams = ('red', 'blue')
        self.obs_dim = self.observation_dim

    def reset(self, randomize: bool | None = None, **kwargs):
        obs = super().reset(**kwargs)
        self.obs_dim = self.observation_dim
        return {'red': obs, 'blue': self.observation('blue')}

    def step(self, actions, use_shield: bool = False):
        if isinstance(actions, dict):
            red = actions.get('red', np.zeros(self.action_dim, dtype=np.float32))
            blue = actions.get('blue')
        else:
            red = actions; blue = None
        if use_shield and self.shield is not None:
            red, _ = self.shield.filter(self, 'red', red)
            if blue is not None:
                blue, _ = self.shield.filter(self, 'blue', blue)
        result = super().step(red, blue)
        return DuelStep({'red': result.obs, 'blue': self.observation('blue')}, {'red': result.reward, 'blue': -result.reward}, bool(result.done), result.info)
