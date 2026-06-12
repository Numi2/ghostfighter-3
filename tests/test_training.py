import os
import pytest
pytest.importorskip('mujoco')
if os.environ.get('RUN_MUJOCO_TESTS') != '1':
    pytest.skip('set RUN_MUJOCO_TESTS=1 to run MuJoCo integration tests', allow_module_level=True)
from pathlib import Path
from ghostfighter3.mujoco_env import MujocoG1DuelEnv
from ghostfighter3.data import generate_dataset
from ghostfighter3.train_bc import train_behavior_clone
from ghostfighter3.config import TrainConfig, ArenaConfig


def test_tiny_training(tmp_path):
    env = MujocoG1DuelEnv(arena=ArenaConfig(max_steps=8), seed=2)
    data = generate_dataset(env, tmp_path / "tiny.npz", episodes=1, steps=5, seed=2)
    policy, md = train_behavior_clone(data, tmp_path / "p.pt", env.obs_dim, env.action_dim, TrainConfig(epochs=1, batch_size=8, hidden=32, seed=2))
    assert policy.exists()
    assert md["obs_dim"] == env.obs_dim
    assert md["action_dim"] == 29
