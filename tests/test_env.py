import os
import pytest
pytest.importorskip('mujoco')
if os.environ.get('RUN_MUJOCO_TESTS') != '1':
    pytest.skip('set RUN_MUJOCO_TESTS=1 to run MuJoCo integration tests', allow_module_level=True)
import numpy as np
from ghostfighter3.env import G1CombatEnv
from ghostfighter3.config import ArenaConfig


def test_env_step_is_finite():
    env = G1CombatEnv(arena=ArenaConfig(max_steps=5), seed=1)
    obs = env.reset()
    assert obs.shape == (env.observation_dim,)
    for _ in range(3):
        step = env.step(np.zeros(env.action_dim, dtype=np.float32))
        assert np.isfinite(step.obs).all()
        assert np.isfinite(step.reward)
        assert 'red_health' in step.info
