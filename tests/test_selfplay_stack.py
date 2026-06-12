from pathlib import Path
import json
import numpy as np
import torch

from ghostfighter3.config import ArenaConfig
from ghostfighter3.domain_randomization import DomainRandomizationConfig, sample_np, sample_torch
from ghostfighter3.isaac_lab_bridge import write_isaac_lab_bridge, write_rollout_scale_presets
from ghostfighter3.selfplay import SelfPlayConfig, load_selfplay_policy, train_population_selfplay
from ghostfighter3.vectorized_backend import SELFPLAY_ROLES, VectorizedG1CombatEnv


def test_domain_randomization_contract():
    cfg = DomainRandomizationConfig()
    rng = np.random.default_rng(0)
    s = sample_np(cfg, rng)
    assert 0.70 <= s.motor_strength <= 1.20
    assert 0 <= s.latency_steps <= 5
    batch = sample_torch(cfg, 8, 'cpu')
    assert batch['mass_scale'].shape == (8,)
    assert 'torque_scale' in batch


def test_vectorized_backend_rollout():
    env = VectorizedG1CombatEnv(4, arena=ArenaConfig(max_steps=4), device='cpu', seed=1)
    obs_r, obs_b = env.reset(progress=0.5)
    assert obs_r.shape == obs_b.shape == (4, env.observation_dim)
    out = env.step(torch.zeros(4, env.action_dim), torch.zeros(4, env.action_dim), red_role='stabilizer', blue_role='striker')
    assert out.reward_red.shape == (4,)
    assert torch.isfinite(out.obs_red).all()


def test_tiny_population_selfplay(tmp_path: Path):
    cfg = SelfPlayConfig(generations=1, num_envs=4, horizon=4, ppo_epochs=1, minibatch_size=8, eval_envs=4, eval_steps=4, hidden=16, seed=3, device='cpu')
    res = train_population_selfplay(tmp_path, cfg, arena=ArenaConfig(max_steps=4))
    assert res['rollout_scale']['total_vectorized_policy_steps'] == 4 * 4 * len(SELFPLAY_ROLES)
    best = tmp_path / 'models' / 'selfplay_best.pt'
    assert best.exists()
    pol = load_selfplay_policy(best)
    env = VectorizedG1CombatEnv(1, arena=ArenaConfig(max_steps=4), device='cpu', seed=4)
    obs, _ = env.reset()
    tau = pol.act(obs[0].cpu().numpy())
    assert tau.shape == (env.action_dim,)
    assert np.isfinite(tau).all()


def test_isaac_lab_bridge_export(tmp_path: Path):
    files = write_isaac_lab_bridge(tmp_path)
    preset = write_rollout_scale_presets(tmp_path)
    assert Path(files['manifest']).exists()
    assert Path(files['task_skeleton']).exists()
    data = json.loads(Path(files['manifest']).read_text())
    assert data['action_dim_per_robot'] == 29
    assert 'striker' in data['roles']
    assert preset.exists()
