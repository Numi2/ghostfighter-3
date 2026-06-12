"""Population-based self-play for GhostFighter 3.

This is the main upgrade over the scripted-teacher pipeline.  Policies are
trained through adversarial rollouts in the vectorized backend, ranked with an
Elo-style league, and exported back to the MuJoCo torque-policy interface.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import time
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Normal

from .config import ArenaConfig
from .constants import J, N_JOINTS, POLICY_TORQUE_SCALE
from .domain_randomization import DomainRandomizationConfig, describe_domain_config, write_domain_config
from .models import anchor_torque_from_obs_np
from .vectorized_backend import SELFPLAY_ROLES, VectorizedG1CombatEnv


@dataclass
class SelfPlayConfig:
    generations: int = 4
    num_envs: int = 256
    horizon: int = 96
    ppo_epochs: int = 3
    minibatch_size: int = 2048
    gamma: float = 0.985
    gae_lambda: float = 0.92
    clip_ratio: float = 0.20
    entropy_coef: float = 0.010
    value_coef: float = 0.50
    learning_rate: float = 2.5e-4
    max_grad_norm: float = 1.0
    hidden: int = 256
    seed: int = 23
    device: str | None = None
    target_steps: int | None = None
    eval_envs: int = 96
    eval_steps: int = 90
    domain_randomization: bool = True

    @property
    def effective_generations(self) -> int:
        if self.target_steps is None:
            return self.generations
        per_gen = max(1, self.num_envs * self.horizon * len(SELFPLAY_ROLES))
        return max(self.generations, int(math.ceil(self.target_steps / per_gen)))


class SelfPlayActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int = N_JOINTS, hidden: int = 256, role: str = "striker") -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden = int(hidden)
        self.role = role
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.actor = nn.Linear(hidden, action_dim)
        self.critic = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.80))
        self._init_role_bias(role)

    def _init_role_bias(self, role: str) -> None:
        with torch.no_grad():
            self.actor.weight.mul_(0.05)
            self.actor.bias.zero_()
            # These are exploration priors, not scripted rollouts. They give the
            # population different starting basins so PPO can discover combat
            # niches quickly in the small reference run. Large runs overwhelm
            # these biases through policy updates.
            def b(name: str, value: float) -> None:
                if name in J:
                    self.actor.bias[J[name]] = value

            if role == "striker":
                for side in ("left", "right"):
                    b(f"{side}_hip_pitch", -0.22)
                    b(f"{side}_knee", 0.18)
                    b(f"{side}_ankle_pitch", -0.08)
                    b(f"{side}_shoulder_pitch", -0.34)
                    b(f"{side}_elbow", -0.38)
                b("waist_yaw", 0.08)
                self.log_std.fill_(-0.65)
            elif role == "defender":
                for side in ("left", "right"):
                    b(f"{side}_hip_pitch", 0.12)
                    b(f"{side}_knee", -0.08)
                    b(f"{side}_shoulder_pitch", 0.20)
                    b(f"{side}_shoulder_roll", 0.12 if side == "left" else -0.12)
                    b(f"{side}_elbow", 0.20)
                self.log_std.fill_(-0.90)
            elif role == "evasive_mover":
                for side, sgn in (("left", 1.0), ("right", -1.0)):
                    b(f"{side}_hip_roll", 0.28 * sgn)
                    b(f"{side}_ankle_roll", 0.22 * sgn)
                    b(f"{side}_hip_pitch", -0.08)
                    b(f"{side}_knee", 0.10)
                b("waist_yaw", -0.16)
                self.log_std.fill_(-0.72)
            elif role == "recovery_specialist":
                for side in ("left", "right"):
                    b(f"{side}_hip_pitch", -0.12)
                    b(f"{side}_knee", 0.32)
                    b(f"{side}_ankle_pitch", -0.20)
                self.log_std.fill_(-0.85)
            elif role == "stabilizer":
                self.log_std.fill_(-1.15)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        mean = torch.tanh(self.actor(h))
        std = torch.exp(self.log_std).expand_as(mean)
        value = self.critic(h).squeeze(-1)
        return mean, std, value

    def distribution(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor, torch.Tensor]:
        mean, std, value = self.forward(obs)
        return Normal(mean, std), mean, value

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, mean, value = self.distribution(obs)
        raw = mean if deterministic else dist.rsample()
        action = torch.clamp(raw, -1.0, 1.0)
        logp = dist.log_prob(action).sum(-1)
        return action, logp, value

    @torch.no_grad()
    def act_np_torque(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs[None, :], dtype=torch.float32, device=next(self.parameters()).device)
        action, _logp, _v = self.act(x, deterministic=True)
        residual = action.cpu().numpy()[0] * POLICY_TORQUE_SCALE
        return (anchor_torque_from_obs_np(obs) + residual).astype(np.float32)


@dataclass
class SelfPlayLoadedPolicy:
    policy: SelfPlayActorCritic
    obs_dim: int
    role: str
    metrics: dict

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.policy.act_np_torque(obs)


def save_selfplay_policy(path: str | Path, policy: SelfPlayActorCritic, metadata: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": policy.state_dict(),
        "obs_dim": policy.obs_dim,
        "action_dim": policy.action_dim,
        "hidden": policy.hidden,
        "role": policy.role,
        "metadata": metadata,
        "policy_type": "population_selfplay_residual_torque_actor_critic",
    }, path)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def load_selfplay_policy(path: str | Path, device: str | torch.device = "cpu") -> SelfPlayLoadedPolicy:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    pol = SelfPlayActorCritic(int(ckpt["obs_dim"]), int(ckpt.get("action_dim", N_JOINTS)), int(ckpt.get("hidden", 256)), str(ckpt.get("role", "striker")))
    pol.load_state_dict(ckpt["state_dict"])
    pol.to(device).eval()
    return SelfPlayLoadedPolicy(pol, int(ckpt["obs_dim"]), str(ckpt.get("role", "striker")), dict(ckpt.get("metadata", {})))


def _compute_gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor, last_value: torch.Tensor, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    # rewards/values/dones: [T, N]
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]
        next_nonterminal = 1.0 - dones[t].float()
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        gae = delta + gamma * lam * next_nonterminal * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def _ppo_update(policy: SelfPlayActorCritic, optimizer: torch.optim.Optimizer, batch: dict[str, torch.Tensor], cfg: SelfPlayConfig) -> dict[str, float]:
    obs = batch["obs"].reshape(-1, batch["obs"].shape[-1])
    actions = batch["actions"].reshape(-1, batch["actions"].shape[-1])
    old_logp = batch["logp"].reshape(-1).detach()
    returns = batch["returns"].reshape(-1).detach()
    adv = batch["advantages"].reshape(-1).detach()
    adv = (adv - adv.mean()) / torch.clamp(adv.std(), min=1e-5)
    n = obs.shape[0]
    idx = torch.arange(n, device=obs.device)
    losses: list[float] = []
    entropies: list[float] = []
    kls: list[float] = []
    for _ in range(cfg.ppo_epochs):
        perm = idx[torch.randperm(n, device=obs.device)]
        for start in range(0, n, cfg.minibatch_size):
            mb = perm[start:start + cfg.minibatch_size]
            dist, _mean, value = policy.distribution(obs[mb])
            new_logp = dist.log_prob(actions[mb]).sum(-1)
            ratio = torch.exp(new_logp - old_logp[mb])
            unclipped = ratio * adv[mb]
            clipped = torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio) * adv[mb]
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = torch.mean((returns[mb] - value) ** 2)
            entropy = dist.entropy().sum(-1).mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()
            losses.append(float(loss.item()))
            entropies.append(float(entropy.item()))
            with torch.no_grad():
                kls.append(float((old_logp[mb] - new_logp).mean().abs().item()))
    return {
        "ppo_loss": float(np.mean(losses)) if losses else 0.0,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
    }


@torch.no_grad()
def _group_actions(policies: list[SelfPlayActorCritic], policy_ids: torch.Tensor, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
    actions = torch.zeros(obs.shape[0], N_JOINTS, device=obs.device)
    for i, pol in enumerate(policies):
        mask = policy_ids == i
        if torch.any(mask):
            a, _lp, _v = pol.act(obs[mask], deterministic=deterministic)
            actions[mask] = a
    return actions


def _collect_rollout_for_role(
    env: VectorizedG1CombatEnv,
    policies: list[SelfPlayActorCritic],
    role_idx: int,
    optimizers: list[torch.optim.Optimizer],
    cfg: SelfPlayConfig,
    progress: float,
) -> tuple[dict[str, float], int]:
    device = env.device
    role = SELFPLAY_ROLES[role_idx]
    policy = policies[role_idx]
    # Mix opponents per environment. This is actual adversarial self-play, not a
    # fixed scripted opponent.
    opp_ids = torch.randint(0, len(policies), (env.num_envs,), device=device)
    # Avoid a policy fighting only itself in small batches.
    opp_ids = torch.where(opp_ids == role_idx, (opp_ids + 1) % len(policies), opp_ids)
    opp_roles = [SELFPLAY_ROLES[int(i)] for i in opp_ids[:1].cpu().numpy()]  # reset accepts a single role label; policies vary per env.
    env.reset(role_red=role, role_blue=opp_roles[0], progress=progress)
    obs = env.observe("red")
    obs_buf = []; act_buf = []; logp_buf = []; val_buf = []; rew_buf = []; done_buf = []
    ep_returns = torch.zeros(env.num_envs, device=device)
    total_damage = 0.0; total_falls = 0.0; total_hits = 0.0
    for _ in range(cfg.horizon):
        action, logp, value = policy.act(obs, deterministic=False)
        with torch.no_grad():
            obs_blue = env.observe("blue")
            blue_action = _group_actions(policies, opp_ids, obs_blue, deterministic=False)
        out = env.step(action, blue_action, red_role=role, blue_role=opp_roles[0])
        obs_buf.append(obs)
        act_buf.append(action)
        logp_buf.append(logp)
        val_buf.append(value)
        rew_buf.append(out.reward_red)
        done_buf.append(out.done.float())
        ep_returns += out.reward_red
        total_damage += float(out.info["blue_damage"].sum().item())
        total_falls += float(out.info["red_fell"].float().sum().item())
        total_hits += float((out.info["blue_damage"] > 0).float().sum().item())
        if torch.any(out.done):
            env.reset(role_red=role, role_blue=opp_roles[0], progress=progress, mask=out.done)
            # Re-sample opponents for reset environments to avoid overfitting.
            new_ids = torch.randint(0, len(policies), (int(out.done.sum().item()),), device=device)
            done_ids = torch.nonzero(out.done, as_tuple=False).flatten()
            opp_ids[done_ids] = torch.where(new_ids == role_idx, (new_ids + 1) % len(policies), new_ids)
        obs = env.observe("red")
    with torch.no_grad():
        _dist, _mean, last_value = policy.distribution(obs)
    rewards = torch.stack(rew_buf)
    values = torch.stack(val_buf)
    dones = torch.stack(done_buf)
    adv, ret = _compute_gae(rewards, values, dones, last_value, cfg.gamma, cfg.gae_lambda)
    batch = {
        "obs": torch.stack(obs_buf).detach(),
        "actions": torch.stack(act_buf).detach(),
        "logp": torch.stack(logp_buf).detach(),
        "advantages": adv.detach(),
        "returns": ret.detach(),
    }
    metrics = _ppo_update(policy, optimizers[role_idx], batch, cfg)
    sim_steps = int(cfg.horizon * env.num_envs)
    metrics.update({
        "role": role,
        "sim_steps": sim_steps,
        "mean_rollout_return": float(ep_returns.mean().item()),
        "damage_dealt_per_1k_steps": float(1000.0 * total_damage / max(1, sim_steps)),
        "hit_events_per_1k_steps": float(1000.0 * total_hits / max(1, sim_steps)),
        "fall_events_per_1k_steps": float(1000.0 * total_falls / max(1, sim_steps)),
    })
    return metrics, sim_steps


@torch.no_grad()
def evaluate_match(
    red: SelfPlayActorCritic,
    blue: SelfPlayActorCritic,
    envs: int = 96,
    steps: int = 90,
    device: str | torch.device | None = None,
    seed: int = 0,
    arena: ArenaConfig | None = None,
    domain_randomization: DomainRandomizationConfig | None = None,
) -> dict[str, float]:
    env = VectorizedG1CombatEnv(envs, arena=arena or ArenaConfig(max_steps=steps), device=device, seed=seed, domain_randomization=domain_randomization)
    env.reset(progress=1.0)
    for _ in range(steps):
        obs_r = env.observe("red")
        obs_b = env.observe("blue")
        ar, _lpr, _vr = red.act(obs_r, deterministic=True)
        ab, _lpb, _vb = blue.act(obs_b, deterministic=True)
        out = env.step(ar, ab)
        if torch.all(out.done):
            break
    # Score by fall, health, and damage. Ties split.
    red_score = env.health_red + 15.0 * out.info["blue_fell"].float() - 15.0 * out.info["red_fell"].float() + 0.8 * env.hits_red
    blue_score = env.health_blue + 15.0 * out.info["red_fell"].float() - 15.0 * out.info["blue_fell"].float() + 0.8 * env.hits_blue
    red_win = (red_score > blue_score).float()
    tie = (torch.abs(red_score - blue_score) < 1e-4).float()
    return {
        "red_win_rate": float((red_win + 0.5 * tie).mean().item()),
        "red_fall_rate": float(out.info["red_fell"].float().mean().item()),
        "blue_fall_rate": float(out.info["blue_fell"].float().mean().item()),
        "red_mean_health": float(env.health_red.mean().item()),
        "blue_mean_health": float(env.health_blue.mean().item()),
        "red_mean_hits": float(env.hits_red.mean().item()),
        "blue_mean_hits": float(env.hits_blue.mean().item()),
    }


def _elo_expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def _update_elo(elo: dict[str, float], a: str, b: str, score_a: float, k: float = 24.0) -> None:
    ea = _elo_expected(elo[a], elo[b])
    eb = 1.0 - ea
    elo[a] += k * (score_a - ea)
    elo[b] += k * ((1.0 - score_a) - eb)


@torch.no_grad()
def evaluate_population(
    policies: list[SelfPlayActorCritic],
    elo: dict[str, float],
    cfg: SelfPlayConfig,
    generation: int,
    arena: ArenaConfig | None = None,
    domain_cfg: DomainRandomizationConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, object]]:
    rows = []
    roles = list(SELFPLAY_ROLES)
    for i, red in enumerate(policies):
        for j, blue in enumerate(policies):
            if i == j:
                continue
            m = evaluate_match(red, blue, envs=cfg.eval_envs, steps=cfg.eval_steps, device=cfg.device, seed=cfg.seed + 1000 + 31 * generation + 7 * i + j, arena=arena, domain_randomization=domain_cfg)
            row = {"generation": generation, "red_role": roles[i], "blue_role": roles[j], **m}
            rows.append(row)
            _update_elo(elo, roles[i], roles[j], m["red_win_rate"])
    df = pd.DataFrame(rows)
    # Exploitability approximation: how badly each policy can be beaten by the
    # current population's best opponent.
    exploitability: dict[str, float] = {}
    failure: dict[str, object] = {}
    for role in roles:
        as_red = df[df["red_role"] == role]
        as_blue = df[df["blue_role"] == role]
        losses_when_red = 1.0 - as_red["red_win_rate"] if len(as_red) else pd.Series(dtype=float)
        losses_when_blue = as_blue["red_win_rate"] if len(as_blue) else pd.Series(dtype=float)
        all_losses = pd.concat([losses_when_red, losses_when_blue], ignore_index=True)
        exploitability[role] = float(all_losses.max()) if len(all_losses) else 0.0
        failure[role] = {
            "fall_rate_as_red_mean": float(as_red["red_fall_rate"].mean()) if len(as_red) else 0.0,
            "fall_rate_as_blue_mean": float(as_blue["blue_fall_rate"].mean()) if len(as_blue) else 0.0,
            "mean_hits_as_red": float(as_red["red_mean_hits"].mean()) if len(as_red) else 0.0,
            "mean_hits_as_blue": float(as_blue["blue_mean_hits"].mean()) if len(as_blue) else 0.0,
            "worst_loss_rate": exploitability[role],
        }
    return df, exploitability, failure


@torch.no_grad()
def policy_diversity(policies: list[SelfPlayActorCritic], cfg: SelfPlayConfig, arena: ArenaConfig | None = None, domain_cfg: DomainRandomizationConfig | None = None) -> dict[str, object]:
    env = VectorizedG1CombatEnv(max(64, cfg.eval_envs), arena=arena or ArenaConfig(max_steps=cfg.eval_steps), device=cfg.device, seed=cfg.seed + 4242, domain_randomization=domain_cfg)
    obs, _ = env.reset(progress=1.0)
    means = []
    entropies = []
    for p in policies:
        dist, mean, _value = p.distribution(obs)
        means.append(mean)
        entropies.append(float(dist.entropy().sum(-1).mean().item()))
    pairwise = []
    roles = list(SELFPLAY_ROLES)
    for i in range(len(policies)):
        for j in range(i + 1, len(policies)):
            l2 = torch.mean((means[i] - means[j]) ** 2).sqrt().item()
            cos = torch.nn.functional.cosine_similarity(means[i].flatten(), means[j].flatten(), dim=0).item()
            pairwise.append({"a": roles[i], "b": roles[j], "action_l2": float(l2), "cosine": float(cos)})
    return {
        "mean_pairwise_action_l2": float(np.mean([x["action_l2"] for x in pairwise])) if pairwise else 0.0,
        "mean_action_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "pairwise": pairwise,
        "role_entropy": dict(zip(roles, entropies)),
    }


def make_selfplay_dashboard(out_dir: str | Path) -> Path:
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    reports = out_dir / "reports"
    league_path = reports / "league_history.csv"
    train_path = reports / "selfplay_training.csv"
    fig_path = reports / "selfplay_dashboard.png"
    if not league_path.exists() or not train_path.exists():
        return fig_path
    league = pd.read_csv(league_path)
    train = pd.read_csv(train_path)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    if "elo" in league:
        for role, g in league.groupby("role"):
            axes[0, 0].plot(g["generation"], g["elo"], marker="o", label=role)
        axes[0, 0].set_title("Population Elo")
        axes[0, 0].set_xlabel("generation"); axes[0, 0].set_ylabel("Elo")
        axes[0, 0].legend(fontsize=7)
    for role, g in train.groupby("role"):
        axes[0, 1].plot(g["global_sim_steps"], g["mean_rollout_return"], marker=".", label=role)
    axes[0, 1].set_title("Self-play reward")
    axes[0, 1].set_xlabel("sim steps"); axes[0, 1].set_ylabel("mean rollout return")
    for role, g in train.groupby("role"):
        axes[1, 0].plot(g["global_sim_steps"], g["damage_dealt_per_1k_steps"], marker=".", label=role)
    axes[1, 0].set_title("Damage events")
    axes[1, 0].set_xlabel("sim steps"); axes[1, 0].set_ylabel("damage / 1k steps")
    if "exploitability" in league:
        for role, g in league.groupby("role"):
            axes[1, 1].plot(g["generation"], g["exploitability"], marker="o", label=role)
        axes[1, 1].set_title("Approx. exploitability")
        axes[1, 1].set_xlabel("generation"); axes[1, 1].set_ylabel("worst loss rate")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    return fig_path


def train_population_selfplay(out_dir: str | Path, cfg: SelfPlayConfig | None = None, arena: ArenaConfig | None = None) -> dict[str, object]:
    cfg = cfg or SelfPlayConfig()
    arena = arena or ArenaConfig(max_steps=cfg.eval_steps)
    out_dir = Path(out_dir)
    reports = out_dir / "reports"; models_dir = out_dir / "models" / "selfplay_population"
    reports.mkdir(parents=True, exist_ok=True); models_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg.device = str(device)
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    domain_cfg = DomainRandomizationConfig() if cfg.domain_randomization else DomainRandomizationConfig(enabled=False).scaled(0.0)
    write_domain_config(out_dir / "generated" / "domain_randomization.json", domain_cfg)
    env = VectorizedG1CombatEnv(cfg.num_envs, arena=ArenaConfig(max_steps=cfg.horizon), device=device, seed=cfg.seed, domain_randomization=domain_cfg)
    policies = [SelfPlayActorCritic(env.observation_dim, env.action_dim, cfg.hidden, role).to(device) for role in SELFPLAY_ROLES]
    optimizers = [torch.optim.AdamW(p.parameters(), lr=cfg.learning_rate, weight_decay=1e-4) for p in policies]
    elo = {role: 1000.0 for role in SELFPLAY_ROLES}
    train_rows = []
    league_rows = []
    match_rows = []
    diversity_history = []
    failure_last: dict[str, object] = {}
    total_steps = 0
    start_time = time.time()
    generations = cfg.effective_generations
    for gen in range(generations):
        progress = (gen + 1) / max(1, generations)
        for role_idx, role in enumerate(SELFPLAY_ROLES):
            m, steps = _collect_rollout_for_role(env, policies, role_idx, optimizers, cfg, progress=progress)
            total_steps += steps
            m.update({"generation": gen, "global_sim_steps": total_steps, "progress": progress})
            train_rows.append(m)
        match_df, exploit, failure = evaluate_population(policies, elo, cfg, gen, arena=arena, domain_cfg=domain_cfg)
        match_rows.extend(match_df.to_dict("records"))
        div = policy_diversity(policies, cfg, arena=arena, domain_cfg=domain_cfg)
        div["generation"] = gen
        diversity_history.append(div)
        failure_last = failure
        for role in SELFPLAY_ROLES:
            league_rows.append({
                "generation": gen,
                "role": role,
                "elo": float(elo[role]),
                "exploitability": float(exploit.get(role, 0.0)),
                "mean_pairwise_action_l2": float(div["mean_pairwise_action_l2"]),
                "mean_action_entropy": float(div["mean_action_entropy"]),
                "global_sim_steps": total_steps,
            })
        gen_dir = models_dir / f"gen_{gen:03d}"
        for role, p in zip(SELFPLAY_ROLES, policies):
            save_selfplay_policy(gen_dir / f"{role}.pt", p, {"generation": gen, "role": role, "global_sim_steps": total_steps, "elo": elo[role]})
        if cfg.target_steps is not None and total_steps >= cfg.target_steps:
            break
    elapsed = time.time() - start_time
    train_df = pd.DataFrame(train_rows)
    league_df = pd.DataFrame(league_rows)
    matches_df = pd.DataFrame(match_rows)
    train_df.to_csv(reports / "selfplay_training.csv", index=False)
    league_df.to_csv(reports / "league_history.csv", index=False)
    matches_df.to_csv(reports / "population_matches.csv", index=False)
    final_elo = sorted(({"role": k, "elo": float(v)} for k, v in elo.items()), key=lambda x: x["elo"], reverse=True)
    pd.DataFrame(final_elo).to_csv(reports / "elo_table.csv", index=False)
    (reports / "diversity_report.json").write_text(json.dumps(diversity_history[-1] if diversity_history else {}, indent=2), encoding="utf-8")
    (reports / "diversity_history.json").write_text(json.dumps(diversity_history, indent=2), encoding="utf-8")
    (reports / "failure_modes.json").write_text(json.dumps(failure_last, indent=2), encoding="utf-8")
    rollout_scale = {
        "backend": "VectorizedG1CombatEnv",
        "device": str(device),
        "num_envs": cfg.num_envs,
        "horizon": cfg.horizon,
        "roles": list(SELFPLAY_ROLES),
        "generations_completed": int(league_df["generation"].max() + 1) if len(league_df) else 0,
        "policy_updates": int(len(train_rows)),
        "total_vectorized_policy_steps": int(total_steps),
        "elapsed_seconds": float(elapsed),
        "throughput_steps_per_second": float(total_steps / max(1e-6, elapsed)),
        "domain_randomization": describe_domain_config(domain_cfg),
    }
    (reports / "rollout_scale.json").write_text(json.dumps(rollout_scale, indent=2), encoding="utf-8")
    best_role = final_elo[0]["role"] if final_elo else SELFPLAY_ROLES[0]
    best_idx = list(SELFPLAY_ROLES).index(best_role)
    final_dir = models_dir / "final"
    for role, p in zip(SELFPLAY_ROLES, policies):
        save_selfplay_policy(final_dir / f"{role}.pt", p, {"role": role, "final_elo": elo[role], "global_sim_steps": total_steps, "config": asdict(cfg)})
    best_path = save_selfplay_policy(out_dir / "models" / "selfplay_best.pt", policies[best_idx], {"role": best_role, "final_elo": elo[best_role], "global_sim_steps": total_steps, "config": asdict(cfg)})
    manifest = {
        "best_policy": str(best_path.relative_to(out_dir)),
        "best_role": best_role,
        "final_elo": final_elo,
        "rollout_scale": rollout_scale,
        "population_dir": str(final_dir.relative_to(out_dir)),
    }
    (models_dir / "population_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    dash = make_selfplay_dashboard(out_dir)
    return {"manifest": manifest, "dashboard": str(dash), "rollout_scale": rollout_scale, "final_elo": final_elo}
