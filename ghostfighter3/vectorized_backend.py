"""GPU/CPU vectorized Unitree-G1 combat rollout backend.

This backend is deliberately separate from MuJoCo.  MuJoCo is used for high-
fidelity validation, while this module is optimized for large batched policy
rollouts and population self-play.  It preserves the Unitree G1 29-DoF action
contract and observation contract used by the MuJoCo environment.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import torch

from .constants import (
    ARM_JOINTS,
    J,
    JOINT_LIMITS,
    LEG_JOINTS,
    N_JOINTS,
    NOMINAL_Q,
    POLICY_TORQUE_SCALE,
    TORQUE_LIMITS,
    WAIST_JOINTS,
)
from .config import ArenaConfig
from .domain_randomization import DomainRandomizationConfig, sample_torch

RoleName = Literal["striker", "defender", "stabilizer", "evasive_mover", "recovery_specialist"]
SELFPLAY_ROLES: tuple[str, ...] = ("striker", "defender", "stabilizer", "evasive_mover", "recovery_specialist")


@dataclass
class TorchStep:
    obs_red: torch.Tensor
    obs_blue: torch.Tensor
    reward_red: torch.Tensor
    reward_blue: torch.Tensor
    done: torch.Tensor
    info: dict[str, torch.Tensor]


class VectorizedG1CombatEnv:
    """Vectorized combat dynamics using the real G1 torque dimension.

    The dynamics are a fast differentiable-ish approximation, not a replacement
    for MuJoCo or Isaac/PhysX.  It is designed for millions of policy steps,
    adversarial curricula, and policy-population ranking, then checkpoints are
    validated in MuJoCo with the generated Unitree G1 duel model.
    """

    observation_dim: int = 4 * N_JOINTS + 3 + 4 + 6 + 3 + 3 + 2 + 2 + 2
    action_dim: int = N_JOINTS

    def __init__(
        self,
        num_envs: int = 1024,
        arena: ArenaConfig | None = None,
        device: str | torch.device | None = None,
        seed: int = 0,
        domain_randomization: DomainRandomizationConfig | None = None,
        max_delay_steps: int = 6,
    ) -> None:
        self.num_envs = int(num_envs)
        self.arena = arena or ArenaConfig(max_steps=160)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        self.generator = torch.Generator(device="cpu").manual_seed(self.seed)
        self.domain_cfg = domain_randomization or DomainRandomizationConfig()
        self.max_delay_steps = int(max_delay_steps)
        self.dt = float(self.arena.timestep * self.arena.frame_skip)

        self.q_lo = torch.as_tensor(JOINT_LIMITS[:, 0], dtype=torch.float32, device=self.device)
        self.q_hi = torch.as_tensor(JOINT_LIMITS[:, 1], dtype=torch.float32, device=self.device)
        self.q_mid = 0.5 * (self.q_lo + self.q_hi)
        self.q_half = torch.clamp(0.5 * (self.q_hi - self.q_lo), min=1e-4)
        self.nominal_q = torch.as_tensor(NOMINAL_Q, dtype=torch.float32, device=self.device)
        self.torque_limits = torch.as_tensor(TORQUE_LIMITS, dtype=torch.float32, device=self.device)
        self.policy_scale = torch.as_tensor(POLICY_TORQUE_SCALE, dtype=torch.float32, device=self.device)

        self.leg_idx = torch.as_tensor(LEG_JOINTS, dtype=torch.long, device=self.device)
        self.arm_idx = torch.as_tensor(ARM_JOINTS, dtype=torch.long, device=self.device)
        self.waist_idx = torch.as_tensor(WAIST_JOINTS, dtype=torch.long, device=self.device)
        self._joint_index = {k: int(v) for k, v in J.items()}

        self.reset()

    def _zeros(self, *shape: int) -> torch.Tensor:
        return torch.zeros(*shape, dtype=torch.float32, device=self.device)

    def reset(self, role_red: str | None = None, role_blue: str | None = None, progress: float = 1.0, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if mask is None:
            n = self.num_envs
            ids = torch.arange(n, device=self.device)
            full = True
        else:
            ids = torch.nonzero(mask, as_tuple=False).flatten().to(self.device)
            n = int(ids.numel())
            full = False
            if n == 0:
                return self.observe("red"), self.observe("blue")

        cfg = self.domain_cfg.scaled(progress)
        domain = sample_torch(cfg, n, self.device)

        if full:
            self.domain = domain
            self.q_red = self.nominal_q.repeat(n, 1) + 0.025 * torch.randn(n, N_JOINTS, device=self.device)
            self.q_blue = self.nominal_q.repeat(n, 1) + 0.025 * torch.randn(n, N_JOINTS, device=self.device)
            self.qd_red = self._zeros(n, N_JOINTS)
            self.qd_blue = self._zeros(n, N_JOINTS)
            self.root_red = self._zeros(n, 3)
            self.root_blue = self._zeros(n, 3)
            self.vel_red = self._zeros(n, 3)
            self.vel_blue = self._zeros(n, 3)
            self.ang_red = self._zeros(n, 3)
            self.ang_blue = self._zeros(n, 3)
            self.upright_red = torch.ones(n, device=self.device)
            self.upright_blue = torch.ones(n, device=self.device)
            self.health_red = torch.full((n,), 100.0, device=self.device)
            self.health_blue = torch.full((n,), 100.0, device=self.device)
            self.hits_red = torch.zeros(n, device=self.device)
            self.hits_blue = torch.zeros(n, device=self.device)
            self.steps = torch.zeros(n, dtype=torch.long, device=self.device)
            self.phase = torch.zeros(n, device=self.device)
            self.last_tau_red = self._zeros(n, N_JOINTS)
            self.last_tau_blue = self._zeros(n, N_JOINTS)
            self.thermal_red = self._zeros(n, N_JOINTS)
            self.thermal_blue = self._zeros(n, N_JOINTS)
            self.done = torch.zeros(n, dtype=torch.bool, device=self.device)
            self.delay_red = self._zeros(self.max_delay_steps + 1, n, N_JOINTS)
            self.delay_blue = self._zeros(self.max_delay_steps + 1, n, N_JOINTS)
            self.delay_cursor = torch.zeros(n, dtype=torch.long, device=self.device)
            self.prev_left_red = self._fist_pos("red", "left")
            self.prev_right_red = self._fist_pos("red", "right")
            self.prev_left_blue = self._fist_pos("blue", "left")
            self.prev_right_blue = self._fist_pos("blue", "right")
        else:
            for k, v in domain.items():
                self.domain[k][ids] = v
            self.q_red[ids] = self.nominal_q + 0.025 * torch.randn(n, N_JOINTS, device=self.device)
            self.q_blue[ids] = self.nominal_q + 0.025 * torch.randn(n, N_JOINTS, device=self.device)
            self.qd_red[ids] = 0.0; self.qd_blue[ids] = 0.0
            self.vel_red[ids] = 0.0; self.vel_blue[ids] = 0.0
            self.ang_red[ids] = 0.0; self.ang_blue[ids] = 0.0
            self.upright_red[ids] = 1.0; self.upright_blue[ids] = 1.0
            self.health_red[ids] = 100.0; self.health_blue[ids] = 100.0
            self.hits_red[ids] = 0.0; self.hits_blue[ids] = 0.0
            self.steps[ids] = 0; self.phase[ids] = 0.0; self.done[ids] = False
            self.last_tau_red[ids] = 0.0; self.last_tau_blue[ids] = 0.0
            self.thermal_red[ids] = 0.0; self.thermal_blue[ids] = 0.0
            self.delay_red[:, ids] = 0.0; self.delay_blue[:, ids] = 0.0

        distance = 0.95 + 0.42 * torch.rand(n, device=self.device)
        yoff = -0.12 + 0.24 * torch.rand(n, device=self.device)
        target_ids = ids if not full else slice(None)
        self.root_red[target_ids, 0] = -0.5 * distance
        self.root_blue[target_ids, 0] = 0.5 * distance
        self.root_red[target_ids, 1] = yoff
        self.root_blue[target_ids, 1] = -yoff
        self.root_red[target_ids, 2] = 0.82 + self.domain["terrain_roughness"][target_ids] * torch.randn(n, device=self.device)
        self.root_blue[target_ids, 2] = 0.82 + self.domain["terrain_roughness"][target_ids] * torch.randn(n, device=self.device)

        if role_red == "recovery_specialist":
            self.root_red[target_ids, 2] -= 0.15 + 0.10 * torch.rand(n, device=self.device)
            self.upright_red[target_ids] = 0.62 + 0.18 * torch.rand(n, device=self.device)
            self.vel_red[target_ids, 0:2] = 0.9 * torch.randn(n, 2, device=self.device)
        if role_blue == "recovery_specialist":
            self.root_blue[target_ids, 2] -= 0.15 + 0.10 * torch.rand(n, device=self.device)
            self.upright_blue[target_ids] = 0.62 + 0.18 * torch.rand(n, device=self.device)
            self.vel_blue[target_ids, 0:2] = 0.9 * torch.randn(n, 2, device=self.device)

        if full:
            self.prev_left_red = self._fist_pos("red", "left")
            self.prev_right_red = self._fist_pos("red", "right")
            self.prev_left_blue = self._fist_pos("blue", "left")
            self.prev_right_blue = self._fist_pos("blue", "right")
        else:
            self.prev_left_red[ids] = self._fist_pos("red", "left")[ids]
            self.prev_right_red[ids] = self._fist_pos("red", "right")[ids]
            self.prev_left_blue[ids] = self._fist_pos("blue", "left")[ids]
            self.prev_right_blue[ids] = self._fist_pos("blue", "right")[ids]
        return self.observe("red"), self.observe("blue")

    def _quat_from_upright(self, upright: torch.Tensor, team: str) -> torch.Tensor:
        # Quaternion is approximate; it exposes orientation health without adding
        # a costly batched rigid-body attitude model.
        tilt = torch.clamp(1.0 - upright, 0.0, 1.0)
        yaw_flip = torch.zeros_like(upright) if team == "red" else torch.ones_like(upright)
        qw = torch.sqrt(torch.clamp(1.0 - 0.25 * tilt, min=0.0))
        qx = 0.20 * tilt * torch.sin(self.phase)
        qy = 0.20 * tilt * torch.cos(self.phase)
        qz = yaw_flip
        q = torch.stack([qw, qx, qy, qz], dim=-1)
        return q / torch.clamp(torch.norm(q, dim=-1, keepdim=True), min=1e-6)

    def _anchor_torque(self, q: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        kp = torch.ones(N_JOINTS, device=self.device) * 4.0
        kd = torch.ones(N_JOINTS, device=self.device) * 0.35
        kp[self.leg_idx] = 34.0; kd[self.leg_idx] = 3.2
        kp[self.waist_idx] = 22.0; kd[self.waist_idx] = 2.2
        kp[self.arm_idx] = 5.0; kd[self.arm_idx] = 0.45
        tau = kp * (self.nominal_q - q) - kd * qd
        return torch.clamp(tau, -0.65 * self.torque_limits, 0.65 * self.torque_limits)

    def _team_state(self, team: str):
        if team == "red":
            return self.q_red, self.qd_red, self.root_red, self.vel_red, self.ang_red, self.upright_red, self.health_red, self.health_blue
        return self.q_blue, self.qd_blue, self.root_blue, self.vel_blue, self.ang_blue, self.upright_blue, self.health_blue, self.health_red

    def observe(self, team: str = "red") -> torch.Tensor:
        q, qd, root, vel, ang, upright, h_self, h_other = self._team_state(team)
        oq, oqd, oroot, ovel, _oang, _oupr, _oh, _os = self._team_state("blue" if team == "red" else "red")
        qn = torch.clamp((q - self.q_mid) / self.q_half, -1.5, 1.5)
        oqn = torch.clamp((oq - self.q_mid) / self.q_half, -1.5, 1.5)
        noise_q = self.domain["encoder_noise_std"].unsqueeze(-1)
        if torch.any(noise_q > 0):
            qn = qn + noise_q * torch.randn_like(qn)
            oqn = oqn + 0.5 * noise_q * torch.randn_like(oqn)
        root_noisy = root + self.domain["imu_noise_std"].unsqueeze(-1) * torch.randn_like(root)
        quat = self._quat_from_upright(upright, team)
        rel = oroot - root
        relv = ovel - vel
        ring = torch.stack([self.arena.half_extent - torch.abs(root[:, 0]), self.arena.half_extent - torch.abs(root[:, 1])], dim=-1)
        obs = torch.cat([
            qn,
            torch.tanh(qd / 8.0),
            oqn,
            torch.tanh(oqd / 8.0),
            root_noisy,
            quat,
            torch.tanh(torch.cat([vel, ang], dim=-1) / 4.0),
            rel,
            torch.tanh(relv / 4.0),
            torch.stack([h_self / 100.0, h_other / 100.0], dim=-1),
            torch.stack([torch.sin(self.phase), torch.cos(self.phase)], dim=-1),
            ring,
        ], dim=-1)
        drop_p = self.domain["observation_dropout_probability"].unsqueeze(-1)
        if torch.any(drop_p > 0):
            mask = (torch.rand_like(obs) > drop_p).float()
            obs = obs * mask
        return obs.float()

    def _delayed(self, tau: torch.Tensor, team: str) -> torch.Tensor:
        buf = self.delay_red if team == "red" else self.delay_blue
        self.delay_cursor = (self.delay_cursor + 1) % (self.max_delay_steps + 1)
        # Write current torques at cursor for all envs, then read per-env delayed slots.
        buf[self.delay_cursor, torch.arange(self.num_envs, device=self.device)] = tau
        delay = torch.clamp(self.domain["actuator_delay_steps"], 0, self.max_delay_steps)
        read = (self.delay_cursor - delay) % (self.max_delay_steps + 1)
        return buf[read, torch.arange(self.num_envs, device=self.device)]

    def _filter_torque(self, action: torch.Tensor, team: str) -> torch.Tensor:
        q = self.q_red if team == "red" else self.q_blue
        qd = self.qd_red if team == "red" else self.qd_blue
        last = self.last_tau_red if team == "red" else self.last_tau_blue
        thermal = self.thermal_red if team == "red" else self.thermal_blue
        action = torch.nan_to_num(torch.clamp(action, -1.0, 1.0))
        tau = self._anchor_torque(q, qd) + action * self.policy_scale
        tau = tau * self.domain["torque_scale"].unsqueeze(-1)
        # Sensor/command latency approximated as a low-pass blend with previous torque.
        latency_blend = torch.clamp(self.domain["latency_steps"].float() / float(max(1, self.max_delay_steps)), 0.0, 0.85).unsqueeze(-1)
        tau = (1.0 - latency_blend) * tau + latency_blend * last
        rate_limit = 0.28 * self.torque_limits.unsqueeze(0)
        tau = last + torch.clamp(tau - last, -rate_limit, rate_limit)
        thermal += 0.00035 * (tau / torch.clamp(self.torque_limits, min=1.0)) ** 2
        thermal *= 0.997
        thermal_scale = torch.clamp(self.domain["thermal_limit_scale"].unsqueeze(-1) - thermal, 0.35, 1.20)
        tau = tau * thermal_scale
        tau = torch.clamp(tau, -self.torque_limits, self.torque_limits)
        tau = self._delayed(tau, team)
        if team == "red":
            self.last_tau_red = tau.detach(); self.thermal_red = thermal.detach()
        else:
            self.last_tau_blue = tau.detach(); self.thermal_blue = thermal.detach()
        return tau

    def _integrate_joints(self, tau: torch.Tensor, team: str) -> None:
        if team == "red":
            q, qd = self.q_red, self.qd_red
        else:
            q, qd = self.q_blue, self.qd_blue
        inertia = torch.clamp(self.domain["inertia_scale"].unsqueeze(-1), min=0.2)
        damping = (0.18 + 0.06 * (torch.arange(N_JOINTS, device=self.device).float() % 5)) * self.domain["joint_damping_scale"].unsqueeze(-1)
        passive = 0.28 * (q - self.nominal_q)
        qdd = (tau / torch.clamp(self.torque_limits, min=1.0) - damping * qd - passive) / inertia
        qd += self.dt * 13.5 * qdd
        qd *= 0.992
        q += self.dt * qd
        hit_lo = q < self.q_lo; hit_hi = q > self.q_hi
        q[:] = torch.minimum(torch.maximum(q, self.q_lo), self.q_hi)
        qd[hit_lo | hit_hi] *= -0.08

    def _drive_from_torque(self, tau: torch.Tensor, team: str) -> tuple[torch.Tensor, torch.Tensor]:
        sign = 1.0 if team == "red" else -1.0
        # Leg and waist torques create approximate COM commands.
        hip_pitch = 0.0
        knee = 0.0
        hip_roll = 0.0
        ankle_roll = 0.0
        waist = 0.0
        for side in ("left", "right"):
            hip_pitch = hip_pitch + tau[:, self._joint_index[f"{side}_hip_pitch"]] / self.torque_limits[self._joint_index[f"{side}_hip_pitch"]]
            knee = knee + tau[:, self._joint_index[f"{side}_knee"]] / self.torque_limits[self._joint_index[f"{side}_knee"]]
            hip_roll = hip_roll + tau[:, self._joint_index[f"{side}_hip_roll"]] / self.torque_limits[self._joint_index[f"{side}_hip_roll"]]
            ankle_roll = ankle_roll + tau[:, self._joint_index[f"{side}_ankle_roll"]] / self.torque_limits[self._joint_index[f"{side}_ankle_roll"]]
        for j in WAIST_JOINTS:
            waist = waist + tau[:, j] / self.torque_limits[j]
        forward = sign * torch.tanh(-0.9 * hip_pitch + 0.35 * knee)
        lateral = torch.tanh(0.75 * hip_roll + 0.35 * ankle_roll + 0.2 * waist)
        return forward, lateral

    def _apply_root_dynamics(self, tau: torch.Tensor, team: str) -> None:
        root = self.root_red if team == "red" else self.root_blue
        vel = self.vel_red if team == "red" else self.vel_blue
        ang = self.ang_red if team == "red" else self.ang_blue
        upright = self.upright_red if team == "red" else self.upright_blue
        forward, lateral = self._drive_from_torque(tau, team)
        friction = torch.clamp(self.domain["dynamic_friction"], 0.15, 2.0)
        mass = torch.clamp(self.domain["mass_scale"], 0.45, 2.0)
        slope = self.domain["terrain_slope_x"]
        vel[:, 0] += self.dt * (0.72 * forward / mass - 0.22 * vel[:, 0] * friction - 0.25 * slope)
        vel[:, 1] += self.dt * (0.56 * lateral / mass - 0.25 * vel[:, 1] * friction - 0.20 * self.domain["terrain_slope_y"])
        push_mask = torch.rand(self.num_envs, device=self.device) < self.domain["external_push_probability"]
        if torch.any(push_mask):
            push = self.domain["external_push_force"] / 85.0
            vel[push_mask, 0:2] += 0.18 * push[push_mask].unsqueeze(-1) * torch.randn(int(push_mask.sum().item()), 2, device=self.device)
        root[:, :2] += self.dt * vel[:, :2]
        root[:, 2] += self.dt * vel[:, 2]
        root[:, 2] += 0.18 * self.dt * (0.82 - root[:, 2])
        # Stability degrades under high velocity, bad joints, boundary pressure, and compliance.
        q = self.q_red if team == "red" else self.q_blue
        qd = self.qd_red if team == "red" else self.qd_blue
        joint_margin = torch.minimum(q - self.q_lo, self.q_hi - q)
        near_limit = torch.mean((joint_margin < 0.045).float(), dim=-1)
        speed_risk = torch.clamp(torch.norm(vel[:, :2], dim=-1) - 0.45, min=0.0)
        torque_risk = torch.mean(torch.abs(tau / torch.clamp(self.torque_limits, min=1.0)), dim=-1)
        ring_margin = torch.minimum(self.arena.half_extent - torch.abs(root[:, 0]), self.arena.half_extent - torch.abs(root[:, 1]))
        boundary_risk = torch.clamp(0.12 - ring_margin, min=0.0) * 2.4
        upright += self.dt * (0.82 - 0.12 * speed_risk - 0.22 * near_limit - 0.06 * torque_risk - boundary_risk - self.domain["floor_compliance"] * 1.3 - upright)
        upright += 0.012 * torch.randn_like(upright) * self.domain["terrain_roughness"]
        upright[:] = torch.clamp(upright, 0.0, 1.0)
        root[:, 2] = torch.clamp(root[:, 2], 0.25, 1.05)
        ang[:, 0] = 0.6 * (1.0 - upright) * torch.sin(self.phase)
        ang[:, 1] = 0.6 * (1.0 - upright) * torch.cos(self.phase)
        ang[:, 2] = 0.15 * lateral

    def _fist_pos(self, team: str, side: str) -> torch.Tensor:
        q = self.q_red if team == "red" else self.q_blue
        root = self.root_red if team == "red" else self.root_blue
        sign = 1.0 if team == "red" else -1.0
        ysign = 1.0 if side == "left" else -1.0
        shoulder_pitch = q[:, self._joint_index[f"{side}_shoulder_pitch"]]
        shoulder_yaw = q[:, self._joint_index[f"{side}_shoulder_yaw"]]
        elbow = q[:, self._joint_index[f"{side}_elbow"]]
        extension = torch.sigmoid(1.8 - 1.4 * elbow - 0.7 * shoulder_pitch)
        lateral = 0.20 * ysign + 0.12 * torch.tanh(shoulder_yaw)
        x = root[:, 0] + sign * (0.28 + 0.48 * extension)
        y = root[:, 1] + lateral
        z = root[:, 2] + 0.05 + 0.10 * torch.tanh(-shoulder_pitch)
        return torch.stack([x, y, z], dim=-1)

    def _score_hits(self, tau_red: torch.Tensor, tau_blue: torch.Tensor) -> dict[str, torch.Tensor]:
        left_red = self._fist_pos("red", "left"); right_red = self._fist_pos("red", "right")
        left_blue = self._fist_pos("blue", "left"); right_blue = self._fist_pos("blue", "right")
        torso_red = self.root_red + torch.tensor([0.0, 0.0, 0.12], device=self.device)
        torso_blue = self.root_blue + torch.tensor([0.0, 0.0, 0.12], device=self.device)

        def side_damage(pos: torch.Tensor, prev: torch.Tensor, torso: torch.Tensor, tau: torch.Tensor, side: str) -> torch.Tensor:
            speed = torch.norm((pos - prev) / max(self.dt, 1e-6), dim=-1)
            dist = torch.norm(pos - torso, dim=-1)
            reach = 0.70
            arm_cols = [self._joint_index[f"{side}_shoulder_pitch"], self._joint_index[f"{side}_shoulder_yaw"], self._joint_index[f"{side}_elbow"]]
            effort = torch.mean(torch.abs(tau[:, arm_cols]) / torch.clamp(self.torque_limits[arm_cols], min=1.0), dim=-1)
            contact = (dist < reach) & (speed > 0.04) & (effort > 0.035)
            raw = torch.clamp(1.8 * (reach - dist) + 0.16 * speed + 2.2 * effort, 0.0, 6.0)
            return raw * contact.float() * (1.08 if side == "right" else 1.0)

        dmg_blue = side_damage(left_red, self.prev_left_red, torso_blue, tau_red, "left") + side_damage(right_red, self.prev_right_red, torso_blue, tau_red, "right")
        dmg_red = side_damage(left_blue, self.prev_left_blue, torso_red, tau_blue, "left") + side_damage(right_blue, self.prev_right_blue, torso_red, tau_blue, "right")
        self.prev_left_red = left_red.detach(); self.prev_right_red = right_red.detach()
        self.prev_left_blue = left_blue.detach(); self.prev_right_blue = right_blue.detach()
        self.health_blue = torch.clamp(self.health_blue - dmg_blue, 0.0, 100.0)
        self.health_red = torch.clamp(self.health_red - dmg_red, 0.0, 100.0)
        self.hits_red += (dmg_blue > 0).float()
        self.hits_blue += (dmg_red > 0).float()
        return {"red_damage": dmg_red, "blue_damage": dmg_blue}

    def _role_reward(self, base: torch.Tensor, role: str | None, team: str, damage_dealt: torch.Tensor, damage_taken: torch.Tensor, fell: torch.Tensor, other_fell: torch.Tensor) -> torch.Tensor:
        q, qd, root, vel, _ang, upright, h_self, h_other = self._team_state(team)
        other_root = self.root_blue if team == "red" else self.root_red
        dist = torch.norm((other_root - root)[:, :2], dim=-1)
        ring_margin = torch.minimum(self.arena.half_extent - torch.abs(root[:, 0]), self.arena.half_extent - torch.abs(root[:, 1]))
        joint_margin = torch.minimum(q - self.q_lo, self.q_hi - q)
        stability = upright + 0.15 * torch.clamp(root[:, 2] - 0.55, min=0.0) - 0.15 * torch.mean((joint_margin < 0.045).float(), dim=-1)
        role = role or "striker"
        if role == "striker":
            return base + 0.10 * damage_dealt - 0.02 * torch.clamp(dist - 0.9, min=0.0) + 0.03 * torch.clamp(0.75 - dist, min=0.0)
        if role == "defender":
            return base - 0.16 * damage_taken + 0.05 * torch.clamp(dist - 0.55, 0.0, 0.8) + 0.06 * stability
        if role == "stabilizer":
            return base + 0.16 * stability - 0.03 * torch.norm(vel[:, :2], dim=-1) - 0.18 * fell.float()
        if role == "evasive_mover":
            lateral_speed = torch.abs(vel[:, 1])
            return base - 0.10 * damage_taken + 0.07 * lateral_speed + 0.05 * torch.clamp(dist - 0.65, 0.0, 0.75) + 0.04 * torch.clamp(ring_margin, 0.0, 0.25)
        if role == "recovery_specialist":
            return base + 0.28 * torch.clamp(upright - 0.62, min=0.0) + 0.10 * torch.clamp(root[:, 2] - 0.62, min=0.0) - 0.12 * fell.float()
        return base

    def step(self, red_action: torch.Tensor, blue_action: torch.Tensor, red_role: str | None = None, blue_role: str | None = None) -> TorchStep:
        red_action = red_action.to(self.device).float()
        blue_action = blue_action.to(self.device).float()
        tau_red = self._filter_torque(red_action, "red")
        tau_blue = self._filter_torque(blue_action, "blue")
        self._integrate_joints(tau_red, "red")
        self._integrate_joints(tau_blue, "blue")
        self._apply_root_dynamics(tau_red, "red")
        self._apply_root_dynamics(tau_blue, "blue")
        damage = self._score_hits(tau_red, tau_blue)
        self.steps += 1
        self.phase += 0.13
        red_ringout = (torch.abs(self.root_red[:, 0]) > self.arena.half_extent) | (torch.abs(self.root_red[:, 1]) > self.arena.half_extent)
        blue_ringout = (torch.abs(self.root_blue[:, 0]) > self.arena.half_extent) | (torch.abs(self.root_blue[:, 1]) > self.arena.half_extent)
        red_fell = (self.root_red[:, 2] < 0.50) | (self.upright_red < 0.44) | red_ringout
        blue_fell = (self.root_blue[:, 2] < 0.50) | (self.upright_blue < 0.44) | blue_ringout
        done = (self.steps >= self.arena.max_steps) | red_fell | blue_fell | (self.health_red <= 0.0) | (self.health_blue <= 0.0)
        base_red = 0.07 * damage["blue_damage"] - 0.08 * damage["red_damage"] + 0.0025 * (self.health_red - self.health_blue) - 1.35 * red_fell.float() + 1.25 * blue_fell.float() + 0.012
        base_blue = 0.07 * damage["red_damage"] - 0.08 * damage["blue_damage"] + 0.0025 * (self.health_blue - self.health_red) - 1.35 * blue_fell.float() + 1.25 * red_fell.float() + 0.012
        rew_red = self._role_reward(base_red, red_role, "red", damage["blue_damage"], damage["red_damage"], red_fell, blue_fell)
        rew_blue = self._role_reward(base_blue, blue_role, "blue", damage["red_damage"], damage["blue_damage"], blue_fell, red_fell)
        self.done = done
        obs_red = self.observe("red")
        obs_blue = self.observe("blue")
        info = {
            "red_fell": red_fell.detach(),
            "blue_fell": blue_fell.detach(),
            "red_health": self.health_red.detach(),
            "blue_health": self.health_blue.detach(),
            "red_hits": self.hits_red.detach(),
            "blue_hits": self.hits_blue.detach(),
            "red_damage": damage["red_damage"].detach(),
            "blue_damage": damage["blue_damage"].detach(),
            "red_ringout": red_ringout.detach(),
            "blue_ringout": blue_ringout.detach(),
        }
        return TorchStep(obs_red, obs_blue, rew_red, rew_blue, done.detach(), info)

    @torch.no_grad()
    def rollout_random(self, steps: int = 128) -> dict[str, float]:
        self.reset(progress=1.0)
        ret = torch.zeros(self.num_envs, device=self.device)
        for _ in range(int(steps)):
            a = torch.randn(self.num_envs, N_JOINTS, device=self.device).clamp(-1, 1)
            b = torch.randn(self.num_envs, N_JOINTS, device=self.device).clamp(-1, 1)
            out = self.step(a, b)
            ret += out.reward_red
            if torch.any(out.done):
                self.reset(mask=out.done)
        return {
            "envs": self.num_envs,
            "steps": int(steps),
            "sim_steps": int(steps * self.num_envs),
            "mean_return": float(ret.mean().item()),
            "fall_rate_red_last": float(out.info["red_fell"].float().mean().item()),
        }
