from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

STYLES = ("pressure", "counter", "evasive", "bully")


def base_joint_name(actuator_name: str) -> str:
    if actuator_name.startswith("red_"):
        return actuator_name[4:]
    if actuator_name.startswith("blue_"):
        return actuator_name[5:]
    return actuator_name


def nominal_pose(joint_names: list[str]) -> np.ndarray:
    q = np.zeros(len(joint_names), dtype=np.float32)
    for i, name in enumerate(joint_names):
        b = base_joint_name(name)
        if "hip_pitch" in b:
            q[i] = -0.08
        elif "knee" in b:
            q[i] = 0.22
        elif "ankle_pitch" in b:
            q[i] = -0.10
        elif "shoulder_pitch" in b:
            q[i] = 0.38
        elif "shoulder_roll" in b:
            q[i] = 0.28 if "left" in b else -0.28
        elif "shoulder_yaw" in b:
            q[i] = 0.10 if "left" in b else -0.10
        elif "elbow" in b:
            q[i] = 0.82
        elif "wrist_roll" in b:
            q[i] = 0.05 if "left" in b else -0.05
    return q


def gain_profile(actuator_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    kp = np.zeros(len(actuator_names), dtype=np.float32)
    kd = np.zeros(len(actuator_names), dtype=np.float32)
    for i, n in enumerate(actuator_names):
        b = base_joint_name(n)
        if any(k in b for k in ("hip", "knee")):
            kp[i], kd[i] = 62.0, 4.0
        elif "ankle" in b:
            kp[i], kd[i] = 40.0, 2.4
        elif "waist" in b:
            kp[i], kd[i] = 35.0, 2.0
        elif any(k in b for k in ("shoulder", "elbow")):
            kp[i], kd[i] = 26.0, 1.5
        else:
            kp[i], kd[i] = 7.0, 0.45
    return kp, kd


@dataclass
class TorqueTeacher:
    style: str = "pressure"
    seed: int = 0

    def target_pose(self, actuator_names: list[str], phase: float, rel: np.ndarray, team: str) -> np.ndarray:
        target = nominal_pose(actuator_names).astype(np.float32)
        dist = float(np.linalg.norm(rel[:2]) + 1e-6)
        forward_drive = np.clip((dist - 0.42), -0.3, 0.5)
        wave = math.sin(phase)
        strike = max(0.0, math.sin(phase * (1.0 if self.style != "bully" else 0.7)))
        counter_guard = 1.0 if self.style == "counter" and dist < 0.75 else 0.0
        evasive = 1.0 if self.style == "evasive" else 0.0
        bully = 1.0 if self.style == "bully" else 0.0
        pressure = 1.0 if self.style == "pressure" else 0.35
        for i, n in enumerate(actuator_names):
            b = base_joint_name(n)
            sign = 1.0 if team == "red" else -1.0
            if "hip_pitch" in b:
                target[i] += -0.025 * pressure * np.clip(forward_drive, -0.2, 0.35)
            elif "ankle_pitch" in b:
                target[i] += 0.018 * pressure * np.clip(forward_drive, -0.2, 0.35)
            elif "hip_yaw" in b:
                target[i] += 0.025 * sign * math.sin(phase * 0.5) * (0.4 + evasive)
            elif "waist_yaw" in b:
                target[i] += 0.20 * sign * math.sin(phase * 0.75) * (0.7 + bully)
            elif "waist_pitch" in b:
                target[i] += -0.05 * pressure + 0.04 * counter_guard
            elif "left_shoulder_pitch" in b:
                target[i] += -0.20 * strike + 0.20 * counter_guard
            elif "left_shoulder_roll" in b:
                target[i] += 0.12 * strike
            elif "left_shoulder_yaw" in b:
                target[i] += 0.28 * strike
            elif "left_elbow" in b:
                target[i] += -0.48 * strike + 0.15 * counter_guard
            elif "right_shoulder_pitch" in b:
                target[i] += -0.18 * max(0.0, -wave) + 0.18 * counter_guard
            elif "right_shoulder_roll" in b:
                target[i] += -0.12 * max(0.0, -wave)
            elif "right_shoulder_yaw" in b:
                target[i] += -0.30 * max(0.0, -wave)
            elif "right_elbow" in b:
                target[i] += -0.42 * max(0.0, -wave) + 0.13 * counter_guard
            elif "wrist_pitch" in b:
                target[i] += 0.04 * wave
        return target

    def action(self, env, team: str, phase: float | None = None) -> np.ndarray:
        if phase is None:
            phase = env.phase
        idx = env.team_actuator_indices[team]
        names = [env.actuator_names[i] for i in idx]
        q = env.get_team_q(team)
        qv = env.get_team_qvel(team)
        rel = env.relative_root(team)
        target = self.target_pose(names, phase, rel, team)
        kp, kd = gain_profile(names)
        tau = kp * (target - q) - kd * qv
        # Body-level balance reflex using root tilt and velocity. Still emitted as joint torques.
        root = env.root_state(team)
        x, y, z = root[0:3]
        linvel = root[7:10]
        # Mild stance damping to prevent the teacher from walking out of the ring during dataset creation.
        for i, n in enumerate(names):
            b = base_joint_name(n)
            if "ankle_pitch" in b:
                tau[i] += -5.0 * linvel[0]
            if "ankle_roll" in b:
                tau[i] += -5.0 * linvel[1]
            if "hip_roll" in b:
                tau[i] += -3.0 * y
        return env.clip_team_action(team, tau)
