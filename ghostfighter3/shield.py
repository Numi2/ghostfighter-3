from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .controllers import nominal_pose, gain_profile

@dataclass
class ShieldReport:
    rejected_fraction: float = 0.0
    joint_limit_interventions: int = 0
    thermal_scale_min: float = 1.0
    risk: float = 0.0

@dataclass
class TorqueSafetyShield:
    torque_rate_fraction: float = 0.18
    joint_margin: float = 0.08
    fall_z: float = 0.50
    thermal_decay: float = 0.996
    thermal_gain: float = 0.00045
    thermal: dict[str, np.ndarray] = field(default_factory=dict)
    last: dict[str, np.ndarray] = field(default_factory=dict)

    def reset(self) -> None:
        self.thermal.clear()
        self.last.clear()

    def filter(self, env, team: str, raw: np.ndarray) -> tuple[np.ndarray, ShieldReport]:
        raw = np.asarray(raw, dtype=np.float32).copy()
        idx = env.team_actuator_indices[team]
        names = [env.actuator_names[i] for i in idx]
        lohi = env.ctrl_ranges[idx]
        q = env.get_team_q(team)
        qv = env.get_team_qvel(team)
        root = env.root_state(team)
        z_risk = float(np.clip((self.fall_z + 0.18 - root[2]) / 0.35, 0.0, 1.0))
        upright = 1.0
        if hasattr(env, "torso_up_z"):
            try:
                upright = float(env.torso_up_z(team))
            except Exception:
                upright = 1.0
        orient_risk = float(np.clip((0.72 - upright) / 0.42, 0.0, 1.0))
        ring_risk = 0.0
        if hasattr(env, "arena"):
            try:
                ring_margin = min(float(env.arena.half_extent - abs(root[0])), float(env.arena.half_extent - abs(root[1])))
                ring_risk = float(np.clip((0.16 - ring_margin) / 0.16, 0.0, 1.0))
            except Exception:
                ring_risk = 0.0
        risk = max(z_risk, orient_risk, ring_risk)
        # Blend toward neutral posture under imminent fall/ring risk. The output remains motor torque.
        if risk > 0:
            neutral = nominal_pose(names)
            kp, kd = gain_profile(names)
            recovery = kp * (neutral - q) - kd * qv
            raw = (1.0 - risk) * raw + risk * recovery
        interventions = 0
        for i, n in enumerate(names):
            qlo, qhi = env.joint_ranges[team][i]
            if q[i] < qlo + self.joint_margin and raw[i] < 0:
                raw[i] *= 0.15
                interventions += 1
            if q[i] > qhi - self.joint_margin and raw[i] > 0:
                raw[i] *= 0.15
                interventions += 1
        raw = np.clip(raw, lohi[:, 0], lohi[:, 1])
        limit = self.torque_rate_fraction * np.maximum(np.abs(lohi[:, 1]), np.abs(lohi[:, 0]))
        prev = self.last.get(team, np.zeros_like(raw))
        rate_limited = prev + np.clip(raw - prev, -limit, limit)
        heat = self.thermal.get(team, np.zeros_like(raw))
        heat = self.thermal_decay * heat + self.thermal_gain * (rate_limited / np.maximum(1.0, np.abs(lohi[:, 1]))) ** 2
        thermal_scale = np.clip(1.0 - heat, 0.35, 1.0)
        out = rate_limited * thermal_scale
        self.last[team] = out.copy()
        self.thermal[team] = heat
        rejected = float(np.mean(np.abs(out - raw) > 1e-3))
        return out.astype(np.float32), ShieldReport(rejected, interventions, float(np.min(thermal_scale)), risk)
