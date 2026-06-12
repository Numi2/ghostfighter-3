import torch

from ghostfighter3.vectorized_backend import VectorizedG1CombatEnv, SELFPLAY_ROLES
from ghostfighter3.constants import N_JOINTS


def test_vectorized_backend_rolls_many_envs():
    env = VectorizedG1CombatEnv(num_envs=8, device='cpu', seed=1)
    obs_r, obs_b = env.reset(role_red=SELFPLAY_ROLES[0], role_blue=SELFPLAY_ROLES[1])
    assert obs_r.shape == (8, env.observation_dim)
    assert obs_b.shape == (8, env.observation_dim)
    action = torch.zeros(8, N_JOINTS)
    out = env.step(action, action, red_role='stabilizer', blue_role='defender')
    assert out.obs_red.shape == (8, env.observation_dim)
    assert out.reward_red.shape == (8,)
    assert out.info['red_health'].shape == (8,)
