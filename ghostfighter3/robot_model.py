"""Small state container used by retargeting and deployment utilities."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .constants import N_JOINTS, NOMINAL_Q

@dataclass
class RobotState:
    q: np.ndarray
    qd: np.ndarray

    @classmethod
    def neutral(cls) -> 'RobotState':
        return cls(NOMINAL_Q.copy(), np.zeros(N_JOINTS, dtype=np.float32))
