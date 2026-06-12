"""Motion and pilot-trace retargeting utilities for Unitree G1.

This module is designed for future simulator-pilot and motion-capture data. It
converts coarse 3D keypoints into G1-compatible joint targets, then into torques
through a PD controller. It is intentionally deterministic and dependency-free so
it can run in the same reference pipeline as the rest of the repo.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .constants import J, JOINT_LIMITS, NOMINAL_Q, N_JOINTS, TORQUE_LIMITS, ARM_JOINTS, LEG_JOINTS
from .robot_model import RobotState


@dataclass
class SkeletonFrame:
    pelvis: np.ndarray
    chest: np.ndarray
    head: np.ndarray
    left_wrist: np.ndarray
    right_wrist: np.ndarray
    left_ankle: np.ndarray
    right_ankle: np.ndarray


def _angle_from_vector(v: np.ndarray, default: float = 0.0) -> float:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return default
    return float(math.atan2(v[0], max(1e-6, abs(v[2]))))


def retarget_skeleton_to_g1(frame: SkeletonFrame, previous: np.ndarray | None = None) -> np.ndarray:
    """Map coarse humanoid keypoints into a feasible G1 29-DoF target pose."""
    q = NOMINAL_Q.copy() if previous is None else 0.45 * np.asarray(previous) + 0.55 * NOMINAL_Q
    torso = frame.chest - frame.pelvis
    q[J["waist_pitch"]] = np.clip(_angle_from_vector(torso, 0.0) * 0.35, -0.35, 0.35)
    q[J["waist_roll"]] = np.clip(math.atan2(torso[1], max(1e-6, abs(torso[2]))) * 0.28, -0.30, 0.30)
    # Arms: wrist relative to shoulder/chest sets guard/strike posture.
    for side, wrist in [("left", frame.left_wrist), ("right", frame.right_wrist)]:
        sign = 1.0 if side == "left" else -1.0
        rel = wrist - frame.chest
        q[J[f"{side}_shoulder_pitch"]] = np.clip(-1.0 - 1.2 * rel[0], -2.2, 0.7)
        q[J[f"{side}_shoulder_roll"]] = np.clip(sign * (0.35 + 1.3 * abs(rel[1])), -1.2, 1.2)
        q[J[f"{side}_shoulder_yaw"]] = np.clip(sign * -0.4 * rel[1], -1.0, 1.0)
        reach = float(np.linalg.norm(rel))
        q[J[f"{side}_elbow"]] = np.clip(1.55 - 2.2 * max(0.0, reach - 0.25), 0.15, 1.8)
        q[J[f"{side}_wrist_pitch"]] = np.clip(-0.4 * rel[2], -0.6, 0.6)
        q[J[f"{side}_wrist_yaw"]] = np.clip(sign * 0.2, -0.5, 0.5)
    # Legs: ankle relative to pelvis sets stance height and step. This is coarse,
    # not IK-complete, but gives useful G1-compatible teacher targets.
    for side, ankle in [("left", frame.left_ankle), ("right", frame.right_ankle)]:
        sign = 1.0 if side == "left" else -1.0
        rel = ankle - frame.pelvis
        q[J[f"{side}_hip_pitch"]] = np.clip(-0.45 * rel[0], -0.8, 0.8)
        q[J[f"{side}_hip_roll"]] = np.clip(sign * (0.04 + 0.25 * rel[1]), -0.35, 0.35)
        q[J[f"{side}_knee"]] = np.clip(0.26 + 0.9 * max(0.0, 0.62 - abs(rel[2])), 0.15, 1.1)
        q[J[f"{side}_ankle_pitch"]] = np.clip(-0.42 * q[J[f"{side}_knee"]], -0.55, 0.2)
        q[J[f"{side}_ankle_roll"]] = np.clip(-0.4 * q[J[f"{side}_hip_roll"]], -0.25, 0.25)
    return np.minimum(np.maximum(q, JOINT_LIMITS[:, 0]), JOINT_LIMITS[:, 1])


class G1PDController:
    """Target-pose to torque adapter for retargeted G1 motion."""

    def __init__(self):
        self.kp = np.ones(N_JOINTS, dtype=np.float64) * 22.0
        self.kd = np.ones(N_JOINTS, dtype=np.float64) * 2.8
        self.kp[LEG_JOINTS] = 45.0; self.kd[LEG_JOINTS] = 5.0
        self.kp[ARM_JOINTS] = 18.0; self.kd[ARM_JOINTS] = 2.0
        for n in ["waist_yaw", "waist_roll", "waist_pitch"]:
            self.kp[J[n]] = 36.0; self.kd[J[n]] = 4.0

    def torque(self, state: RobotState, q_target: np.ndarray) -> np.ndarray:
        tau = self.kp * (np.asarray(q_target, dtype=np.float64) - state.q) - self.kd * state.qd
        return np.clip(tau, -TORQUE_LIMITS, TORQUE_LIMITS)
