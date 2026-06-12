import os
import pytest
pytest.importorskip('mujoco')
if os.environ.get('RUN_MUJOCO_TESTS') != '1':
    pytest.skip('set RUN_MUJOCO_TESTS=1 to run MuJoCo integration tests', allow_module_level=True)
import numpy as np
from ghostfighter3.config import ArenaConfig
from ghostfighter3.env import G1CombatEnv
from ghostfighter3.shield import TorqueSafetyShield
from ghostfighter3.constants import TORQUE_LIMITS


def test_shield_clips_torque():
    env = G1CombatEnv(arena=ArenaConfig(max_steps=4), seed=8)
    shield = TorqueSafetyShield()
    raw = TORQUE_LIMITS * 4
    out, report = shield.filter(env, 'red', raw)
    assert out.shape == raw.shape
    assert (abs(out) <= TORQUE_LIMITS + 1e-5).all()
    assert 0 <= report.rejected_fraction <= 1
