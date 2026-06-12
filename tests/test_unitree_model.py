from ghostfighter3.config import SOURCE_G1_XML
from ghostfighter3.unitree_model import load_g1_spec


def test_g1_spec_has_29_actuated_joints():
    spec = load_g1_spec(SOURCE_G1_XML)
    assert spec.model_name == 'g1_29dof_rev_1_0'
    assert spec.dof == 29
    assert spec.total_mass > 25
    assert spec.joint_names[0] == 'left_hip_pitch_joint'
    assert spec.joint_names[-1] == 'right_wrist_yaw_joint'
    assert len(spec.mesh_files) >= 30
