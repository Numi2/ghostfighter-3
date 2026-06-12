"""Isaac Lab task config exported by GhostFighter 3.

Place this package on PYTHONPATH inside an Isaac Lab/Isaac Sim environment.
The config maps GhostFighter's Unitree G1 raw-torque duel contract to a
manager-based RL task.  Reward and event functions below are intentionally
plain functions so they can be moved into an Isaac Lab extension without
rewriting the learning code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch

TASK_NAME = 'GhostFighterG1Duel'
DUEL_MJCF_PATH = Path('/mnt/data/ghostfighter3_selfplay/reference_run_selfplay/generated/g1_duel_primitive.xml')
NUM_ENVS = 4096
EPISODE_LENGTH_S = 8.0
SIM_DT = 0.005
DECIMATION = 4
ACTION_DIM_PER_ROBOT = 29
TOTAL_ACTION_DIM = 58
JOINT_NAMES = ['left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint', 'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint', 'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', 'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint', 'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']
DOMAIN_RANDOMIZATION = {'enabled': True, 'mass_scale': (0.85, 1.15), 'inertia_scale': (0.75, 1.3), 'static_friction': (0.45, 1.45), 'dynamic_friction': (0.35, 1.2), 'floor_compliance': (0.0, 0.035), 'latency_steps': (0, 5), 'actuator_delay_steps': (0, 4), 'motor_strength': (0.7, 1.2), 'joint_damping_scale': (0.55, 1.85), 'imu_noise_std': (0.0, 0.045), 'encoder_noise_std': (0.0, 0.018), 'contact_restitution': (0.0, 0.28), 'battery_voltage_scale': (0.76, 1.06), 'thermal_limit_scale': (0.62, 1.12), 'terrain_slope_x': (-0.045, 0.045), 'terrain_slope_y': (-0.045, 0.045), 'terrain_roughness': (0.0, 0.045), 'external_push_probability': 0.018, 'external_push_force': (0.0, 85.0), 'observation_dropout_probability': 0.003}


@dataclass
class GhostFighterIsaacTaskSpec:
    task_name: str = TASK_NAME
    mjcf_path: str = str(DUEL_MJCF_PATH)
    num_envs: int = NUM_ENVS
    episode_length_s: float = EPISODE_LENGTH_S
    sim_dt: float = SIM_DT
    decimation: int = DECIMATION
    action_dim_per_robot: int = ACTION_DIM_PER_ROBOT
    total_action_dim: int = TOTAL_ACTION_DIM
    observation_terms: tuple[str, ...] = (
        "joint_position_normalized",
        "joint_velocity_scaled",
        "opponent_joint_position_normalized",
        "opponent_joint_velocity_scaled",
        "root_pose",
        "root_velocity",
        "opponent_relative_pose",
        "health_and_contacts",
        "ring_margin",
    )
    action_contract: str = "normalized residual raw torque; clamp to [-1, 1], scale by actuator effort, then apply shield/limits"


def compute_rewards(state: dict[str, torch.Tensor], role: str = "striker") -> torch.Tensor:
    """Reward contract matching GhostFighter's vectorized self-play backend."""
    damage_dealt = state.get("damage_dealt", torch.zeros_like(state["upright"]))
    damage_taken = state.get("damage_taken", torch.zeros_like(state["upright"]))
    fell = state.get("fell", torch.zeros_like(state["upright"], dtype=torch.bool)).float()
    other_fell = state.get("other_fell", torch.zeros_like(state["upright"], dtype=torch.bool)).float()
    health_adv = state.get("health_self", 100.0) - state.get("health_other", 100.0)
    base = 0.07 * damage_dealt - 0.08 * damage_taken + 0.0025 * health_adv - 1.35 * fell + 1.25 * other_fell + 0.012
    dist = state.get("opponent_distance", torch.ones_like(base))
    upright = state.get("upright", torch.ones_like(base))
    speed = state.get("xy_speed", torch.zeros_like(base))
    ring_margin = state.get("ring_margin", torch.ones_like(base))
    if role == "striker":
        return base + 0.10 * damage_dealt - 0.02 * torch.clamp(dist - 0.9, min=0.0) + 0.03 * torch.clamp(0.75 - dist, min=0.0)
    if role == "defender":
        return base - 0.16 * damage_taken + 0.05 * torch.clamp(dist - 0.55, 0.0, 0.8) + 0.06 * upright
    if role == "stabilizer":
        return base + 0.16 * upright - 0.03 * speed - 0.18 * fell
    if role == "evasive_mover":
        return base - 0.10 * damage_taken + 0.07 * state.get("lateral_speed", speed * 0.0) + 0.04 * torch.clamp(ring_margin, 0.0, 0.25)
    if role == "recovery_specialist":
        return base + 0.28 * torch.clamp(upright - 0.62, min=0.0) - 0.12 * fell
    return base


def domain_randomization_events() -> dict:
    """Ranges to register as Isaac Lab randomization/event terms."""
    return DOMAIN_RANDOMIZATION


# Isaac Lab integration note:
# In an Isaac Lab extension, create a ManagerBasedRLEnvCfg using this spec,
# import the two-G1 MJCF as the articulation asset, attach one raw-torque action
# term per G1 articulation, register compute_rewards via reward terms, and map
# DOMAIN_RANDOMIZATION into event terms for mass/inertia/friction/actuator/noise.
# The tested repository backend remains the drop-in fallback when Isaac Lab is
# not installed.
