"""Behavior cloning trainer."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import TrainConfig
from .dataset import CombatDataset
from .models import TorquePolicyNet, save_policy


@dataclass
class TrainResult:
    policy: TorquePolicyNet
    metrics: dict
    path: Path


def train_behavior_cloning(dataset: CombatDataset, out_dir: str | Path, cfg: TrainConfig | None = None) -> TrainResult:
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    obs = torch.as_tensor(dataset.observations, dtype=torch.float32)
    target = torch.as_tensor(dataset.target_normalized(), dtype=torch.float32)
    ds = TensorDataset(obs, target)
    loader = DataLoader(ds, batch_size=min(cfg.batch_size, len(ds)), shuffle=True)
    pol = TorquePolicyNet(obs.shape[1], hidden=cfg.hidden, depth=3)
    opt = torch.optim.AdamW(pol.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)
    hist: list[float] = []
    for _ in range(cfg.epochs):
        total = 0.0; n = 0
        for xb, yb in loader:
            pred = pol(xb)
            loss = torch.mean((pred - yb) ** 2)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * len(xb); n += len(xb)
        hist.append(total / max(1, n))
    metrics = {'epochs': cfg.epochs, 'final_mse_norm_torque': float(hist[-1]), 'loss_history': hist, 'samples': int(len(dataset.observations))}
    out_dir = Path(out_dir)
    path = save_policy(out_dir / 'bc_policy.pt', pol, int(obs.shape[1]), metrics, cfg.hidden, 3)
    return TrainResult(pol, metrics, path)


def train_behavior_clone(data, policy_path, obs_dim=None, action_dim=None, cfg=None):
    """Compatibility alias returning (policy_path, metadata)."""
    from pathlib import Path
    from .dataset import CombatDataset
    cfg = cfg or TrainConfig()
    dataset = CombatDataset.load(data) if isinstance(data, (str, Path)) else data
    result = train_behavior_cloning(dataset, Path(policy_path).parent, cfg)
    target = Path(policy_path)
    if result.path != target:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(result.path.read_bytes())
    md = {"obs_dim": int(dataset.observations.shape[1]), "action_dim": int(dataset.actions_nm.shape[1]), **result.metrics}
    return target, md
