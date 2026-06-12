from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

class FightDataset(Dataset):
    def __init__(self, npz_path: str | Path):
        data = np.load(npz_path, allow_pickle=True)
        if "obs" in data:
            obs = data["obs"]; action = data["action"]; style = data["style"]
        else:
            from .constants import POLICY_TORQUE_SCALE
            obs = data["observations"]
            action = np.clip(data["actions_nm"] / POLICY_TORQUE_SCALE[None, :], -1.0, 1.0)
            style = data["style_ids"]
        self.obs = torch.as_tensor(obs, dtype=torch.float32)
        self.action = torch.as_tensor(action, dtype=torch.float32)
        self.style = torch.as_tensor(style, dtype=torch.long)
    def __len__(self) -> int:
        return int(self.obs.shape[0])
    def __getitem__(self, idx: int):
        return self.obs[idx], self.style[idx], self.action[idx]

class TorquePolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 192, styles: int = 4):
        super().__init__()
        self.style = nn.Embedding(styles, 16)
        self.net = nn.Sequential(
            nn.Linear(obs_dim + 16, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, action_dim), nn.Tanh(),
        )
    def forward(self, obs: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        emb = self.style(style)
        return self.net(torch.cat([obs, emb], dim=-1))
    @torch.no_grad()
    def act(self, obs: np.ndarray, style_id: int, torque_scale: np.ndarray) -> np.ndarray:
        self.eval()
        o = torch.as_tensor(obs[None], dtype=torch.float32)
        s = torch.as_tensor([style_id], dtype=torch.long)
        a = self.forward(o, s).cpu().numpy()[0]
        return (a * torque_scale).astype(np.float32)


def save_policy(policy: TorquePolicy, path: str | Path, metadata: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": policy.state_dict(), "metadata": metadata}, path)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return path


def load_policy(path: str | Path) -> tuple[TorquePolicy, dict]:
    ckpt = torch.load(path, map_location="cpu")
    md = ckpt["metadata"]
    pol = TorquePolicy(md["obs_dim"], md["action_dim"], md.get("hidden", 192), md.get("styles", 4))
    pol.load_state_dict(ckpt["state_dict"])
    return pol, md
