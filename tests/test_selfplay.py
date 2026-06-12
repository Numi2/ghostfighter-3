from pathlib import Path

from ghostfighter3.selfplay import SelfPlayConfig, train_population_selfplay, load_selfplay_policy


def test_population_selfplay_smoke(tmp_path: Path):
    cfg = SelfPlayConfig(generations=1, num_envs=4, horizon=2, ppo_epochs=1, minibatch_size=16, eval_envs=4, eval_steps=2, hidden=32, device='cpu', seed=3)
    result = train_population_selfplay(tmp_path, cfg)
    assert result['rollout_scale']['total_vectorized_policy_steps'] == 40
    assert (tmp_path / 'reports' / 'league_history.csv').exists()
    assert (tmp_path / 'reports' / 'failure_modes.json').exists()
    assert (tmp_path / 'models' / 'selfplay_best.pt').exists()
    pol = load_selfplay_policy(tmp_path / 'models' / 'selfplay_best.pt')
    assert pol.role in {x['role'] for x in result['final_elo']}
