import os
import pytest
pytest.importorskip('mujoco')
if os.environ.get('RUN_MUJOCO_TESTS') != '1':
    pytest.skip('set RUN_MUJOCO_TESTS=1 to run MuJoCo integration tests', allow_module_level=True)
import numpy as np
from ghostfighter3.mujoco_env import MujocoG1DuelEnv
from ghostfighter3.controllers import TorqueTeacher
from ghostfighter3.shield import TorqueSafetyShield


def test_env_step_teacher():
    env = MujocoG1DuelEnv(shield=TorqueSafetyShield(), seed=1)
    obs = env.reset(randomize=False)
    assert obs["red"].shape == obs["blue"].shape
    teachers = {"red": TorqueTeacher("pressure"), "blue": TorqueTeacher("counter")}
    for _ in range(3):
        actions = {team: teachers[team].action(env, team) for team in env.teams}
        result = env.step(actions, use_shield=True)
    assert isinstance(result.done, bool)
    assert np.isfinite(result.observations["red"]).all()
    assert env.action_dim == 29
