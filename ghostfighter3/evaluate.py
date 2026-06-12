"""Policy evaluation and ablations."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .config import ArenaConfig
from .env import G1CombatEnv
from .controllers import STYLES
from .models import LoadedPolicy, TorquePolicyNet, anchor_torque_from_obs_np
from .constants import TORQUE_LIMITS, POLICY_TORQUE_SCALE
from .shield import TorqueSafetyShield


def _act(policy, obs: np.ndarray) -> np.ndarray:
    if isinstance(policy, LoadedPolicy):
        return policy.act(obs)
    # Loaded population self-play policies expose act(obs)->torque. Raw
    # SelfPlayActorCritic modules also have an act method, but their signature
    # expects tensors, so only duck-type non-nn.Module wrappers here.
    import torch
    if hasattr(policy, 'act') and not isinstance(policy, torch.nn.Module):
        return np.asarray(policy.act(obs), dtype=np.float32)
    # Raw Torch policy: outputs normalized torque residual.
    policy.eval()
    with torch.no_grad():
        norm = policy(torch.as_tensor(obs[None, :], dtype=torch.float32)).cpu().numpy()[0]
    return anchor_torque_from_obs_np(obs) + np.clip(norm, -1.0, 1.0).astype(np.float32) * POLICY_TORQUE_SCALE


def run_episode(policy, arena: ArenaConfig | None = None, seed: int = 0, safety: bool = False, stress: bool = False, model_path: str | Path | None = None, record: bool = False) -> dict:
    arena = arena or ArenaConfig()
    env = G1CombatEnv(arena=arena, model_path=model_path, seed=seed, opponent_style=STYLES[(seed + 1) % len(STYLES)])
    rng = np.random.default_rng(seed)
    distance = float(rng.uniform(0.78, 1.08)) if stress else float(rng.uniform(0.92, 1.22))
    obs = env.reset(distance=distance, red_style=STYLES[seed % len(STYLES)], blue_style=STYLES[(seed + 1) % len(STYLES)], damage=float(0.25 if stress else 0.0))
    if stress:
        # A deterministic initial shove and velocity bias. This is a sim-to-real style stressor, not a game event.
        env.data.qvel[env.root_qvel_adr['red'] + 0] += float(rng.uniform(-0.35, 0.35))
        env.data.qvel[env.root_qvel_adr['red'] + 1] += float(rng.uniform(-0.35, 0.35))
    shield = TorqueSafetyShield()
    frames = []
    total = 0.0
    shield_reject = []
    joint_interventions = []
    for _ in range(arena.max_steps):
        tau = _act(policy, obs)
        if stress and rng.random() < 0.08:
            tau = tau + rng.normal(0, 0.06, size=tau.shape).astype(np.float32) * TORQUE_LIMITS
        if safety:
            tau, rep = shield.filter(env, 'red', tau)
            shield_reject.append(rep.rejected_fraction)
            joint_interventions.append(rep.joint_limit_interventions)
        result = env.step(tau)
        total += result.reward
        obs = result.obs
        if record:
            frames.append(None)  # render.py uses the environment directly for image capture.
        if result.done:
            break
    info = result.info if 'result' in locals() else {}
    return {
        'return': float(total),
        'steps': int(env.step_count),
        'red_health': float(env.health['red']),
        'blue_health': float(env.health['blue']),
        'red_fell': bool(info.get('red_fell', False)),
        'blue_fell': bool(info.get('blue_fell', False)),
        'red_hits': int(env.hits['red']),
        'blue_hits': int(env.hits['blue']),
        'shield_rejected_fraction_mean': float(np.mean(shield_reject)) if shield_reject else 0.0,
        'shield_joint_interventions_mean': float(np.mean(joint_interventions)) if joint_interventions else 0.0,
        'stress': bool(stress),
        'safety': bool(safety),
    }


def evaluate_policy(policy, episodes: int = 6, arena: ArenaConfig | None = None, seed: int = 0, safety: bool = False, stress: bool = False, model_path: str | Path | None = None) -> pd.DataFrame:
    rows = []
    for i in range(episodes):
        row = run_episode(policy, arena=arena, seed=seed + i, safety=safety, stress=stress, model_path=model_path)
        row['episode'] = i
        rows.append(row)
    return pd.DataFrame(rows)


def save_evaluation(df: pd.DataFrame, out_dir: str | Path, name: str) -> dict:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f'{name}.csv', index=False)
    summary = {
        'episodes': int(len(df)),
        'mean_return': float(df['return'].mean()),
        'red_fall_rate': float(df['red_fell'].mean()),
        'blue_fall_rate': float(df['blue_fell'].mean()),
        'mean_red_health': float(df['red_health'].mean()),
        'mean_blue_health': float(df['blue_health'].mean()),
        'mean_red_hits': float(df['red_hits'].mean()),
        'shield_rejected_fraction_mean': float(df['shield_rejected_fraction_mean'].mean()),
    }
    (out_dir / f'{name}_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary
