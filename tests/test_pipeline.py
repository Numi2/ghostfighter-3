import os
import pytest
pytest.importorskip('mujoco')
if os.environ.get('RUN_MUJOCO_TESTS') != '1':
    pytest.skip('set RUN_MUJOCO_TESTS=1 to run MuJoCo integration tests', allow_module_level=True)
from pathlib import Path
from ghostfighter3.config import ArenaConfig, TrainConfig
from ghostfighter3.dataset import generate_teacher_dataset
from ghostfighter3.train_bc import train_behavior_cloning
from ghostfighter3.evaluate import evaluate_policy


def test_mini_pipeline(tmp_path: Path):
    arena = ArenaConfig(max_steps=8)
    ds = generate_teacher_dataset(episodes=2, steps=8, seed=5, arena=arena)
    assert ds.observations.shape[0] >= 8
    res = train_behavior_cloning(ds, tmp_path / 'models', TrainConfig(epochs=1, batch_size=16, hidden=32, seed=5))
    df = evaluate_policy(res.policy, episodes=1, arena=arena, safety=True, stress=True, seed=6)
    assert len(df) == 1
    assert 'red_fell' in df.columns
