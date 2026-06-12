"""Joint constants generated from the bundled Unitree G1 29-DoF MJCF."""
from __future__ import annotations
import numpy as np
from .config import SOURCE_G1_XML
from .unitree_model import load_g1_spec

_SPEC = load_g1_spec(SOURCE_G1_XML)
OFFICIAL_JOINT_NAMES = list(_SPEC.joint_names)
BASE_JOINT_NAMES = [n[:-6] if n.endswith('_joint') else n for n in OFFICIAL_JOINT_NAMES]
JOINT_NAMES = OFFICIAL_JOINT_NAMES
N_JOINTS = len(JOINT_NAMES)
J = {name: i for i, name in enumerate(BASE_JOINT_NAMES)}
J.update({name: i for i, name in enumerate(OFFICIAL_JOINT_NAMES)})
BASE_TO_OFFICIAL = dict(zip(BASE_JOINT_NAMES, OFFICIAL_JOINT_NAMES))
OFFICIAL_TO_BASE = dict(zip(OFFICIAL_JOINT_NAMES, BASE_JOINT_NAMES))
JOINT_LIMITS = np.asarray([j.qrange for j in _SPEC.joints], dtype=np.float32)
TORQUE_LIMITS = np.asarray([max(abs(j.torque_range[0]), abs(j.torque_range[1])) for j in _SPEC.joints], dtype=np.float32)
TORQUE_RANGES = np.asarray([j.torque_range for j in _SPEC.joints], dtype=np.float32)
# Scale used by neural policies. Smaller than hard actuator limits so behavior-cloning targets are numerically visible.
POLICY_TORQUE_SCALE = np.maximum(10.0, 0.18 * TORQUE_LIMITS).astype(np.float32)
NOMINAL_Q = np.zeros(N_JOINTS, dtype=np.float32)
for side in ('left','right'):
    NOMINAL_Q[J[f'{side}_hip_pitch']] = -0.08
    NOMINAL_Q[J[f'{side}_knee']] = 0.22
    NOMINAL_Q[J[f'{side}_ankle_pitch']] = -0.10
    NOMINAL_Q[J[f'{side}_shoulder_pitch']] = 0.38
    NOMINAL_Q[J[f'{side}_elbow']] = 0.82
NOMINAL_Q[J['left_shoulder_roll']] = 0.28
NOMINAL_Q[J['right_shoulder_roll']] = -0.28
NOMINAL_Q[J['left_shoulder_yaw']] = 0.10
NOMINAL_Q[J['right_shoulder_yaw']] = -0.10
LEG_JOINTS = [J[n] for n in BASE_JOINT_NAMES if any(k in n for k in ('hip','knee','ankle'))]
ARM_JOINTS = [J[n] for n in BASE_JOINT_NAMES if any(k in n for k in ('shoulder','elbow','wrist'))]
WAIST_JOINTS = [J[n] for n in BASE_JOINT_NAMES if 'waist' in n]
LEFT_ARM = [J[n] for n in BASE_JOINT_NAMES if n.startswith('left_') and any(k in n for k in ('shoulder','elbow','wrist'))]
RIGHT_ARM = [J[n] for n in BASE_JOINT_NAMES if n.startswith('right_') and any(k in n for k in ('shoulder','elbow','wrist'))]
LEFT_LEG = [J[n] for n in BASE_JOINT_NAMES if n.startswith('left_') and any(k in n for k in ('hip','knee','ankle'))]
RIGHT_LEG = [J[n] for n in BASE_JOINT_NAMES if n.startswith('right_') and any(k in n for k in ('hip','knee','ankle'))]
ROBOT_PROFILE = {
    'robot': 'Unitree G1',
    'variant': 'g1_29dof_rev_1_0',
    'dof': N_JOINTS,
    'total_inertial_mass_kg_from_mjcf': _SPEC.total_mass,
    'joint_names': OFFICIAL_JOINT_NAMES,
}
