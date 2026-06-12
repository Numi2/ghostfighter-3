"""PyTorch torque policy models."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn

from .constants import N_JOINTS, TORQUE_LIMITS, JOINT_LIMITS, NOMINAL_Q, LEG_JOINTS, ARM_JOINTS, WAIST_JOINTS, POLICY_TORQUE_SCALE


def anchor_torque_from_obs_np(obs: np.ndarray) -> np.ndarray:
    """Whole-body nominal-posture stabilizer reconstructed from the observation.

    The neural policy is trained as a residual over this stabilizer.  This keeps
    the interface torque-level while avoiding pure open-loop imitation collapse.
    """
    x = np.asarray(obs, dtype=np.float32)
    one = x.ndim == 1
    if one:
        x = x[None, :]
    qn = x[:, :N_JOINTS]
    qvn = x[:, N_JOINTS:2*N_JOINTS]
    mid = (JOINT_LIMITS[:, 0] + JOINT_LIMITS[:, 1]) * 0.5
    half = np.maximum(1e-4, (JOINT_LIMITS[:, 1] - JOINT_LIMITS[:, 0]) * 0.5)
    q = mid[None, :] + np.clip(qn, -1.5, 1.5) * half[None, :]
    qv = np.arctanh(np.clip(qvn, -0.995, 0.995)) * 8.0
    kp = np.ones(N_JOINTS, dtype=np.float32) * 4.0
    kd = np.ones(N_JOINTS, dtype=np.float32) * 0.35
    kp[LEG_JOINTS] = 34.0; kd[LEG_JOINTS] = 3.2
    kp[WAIST_JOINTS] = 22.0; kd[WAIST_JOINTS] = 2.2
    kp[ARM_JOINTS] = 5.0; kd[ARM_JOINTS] = 0.45
    tau = kp[None, :] * (NOMINAL_Q[None, :] - q) - kd[None, :] * qv
    tau = np.clip(tau, -0.65 * TORQUE_LIMITS[None, :], 0.65 * TORQUE_LIMITS[None, :]).astype(np.float32)
    return tau[0] if one else tau


class TorquePolicyNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 192, depth: int = 3, action_dim: int = N_JOINTS):
        super().__init__()
        layers: list[nn.Module] = []
        d = obs_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


@dataclass
class LoadedPolicy:
    policy: TorquePolicyNet
    obs_dim: int
    metrics: dict

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.policy.eval()
        with torch.no_grad():
            x = torch.as_tensor(obs[None, :], dtype=torch.float32)
            norm = self.policy(x).cpu().numpy()[0]
        return anchor_torque_from_obs_np(obs) + np.clip(norm, -1.0, 1.0).astype(np.float32) * POLICY_TORQUE_SCALE


def save_policy(path: str | Path, policy: TorquePolicyNet, obs_dim: int, metrics: dict, hidden: int, depth: int) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': policy.state_dict(), 'obs_dim': obs_dim, 'hidden': hidden, 'depth': depth, 'metrics': metrics, 'policy_type': 'residual_torque_over_nominal_anchor'}, path)
    (path.parent / 'policy_card.json').write_text(json.dumps({'obs_dim': obs_dim, 'hidden': hidden, 'depth': depth, 'metrics': metrics, 'policy_type': 'residual_torque_over_nominal_anchor'}, indent=2), encoding='utf-8')
    try:
        scripted = torch.jit.trace(policy.cpu().eval(), torch.zeros(1, obs_dim))
        scripted.save(str(path.parent / 'bc_policy_torchscript.pt'))
    except Exception:
        pass
    return path


def load_policy(path: str | Path) -> LoadedPolicy:
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    pol = TorquePolicyNet(int(ckpt['obs_dim']), hidden=int(ckpt.get('hidden', 192)), depth=int(ckpt.get('depth', 3)))
    pol.load_state_dict(ckpt['state_dict'])
    pol.eval()
    return LoadedPolicy(pol, int(ckpt['obs_dim']), dict(ckpt.get('metrics', {})))
