import os
import pytest
pytest.importorskip('mujoco')
if os.environ.get('RUN_MUJOCO_TESTS') != '1':
    pytest.skip('set RUN_MUJOCO_TESTS=1 to run MuJoCo integration tests', allow_module_level=True)
from pathlib import Path
import mujoco
from ghostfighter3.config import SOURCE_G1_XML
from ghostfighter3.unitree_model import load_g1_spec
from ghostfighter3.mjcf_builder import build_g1_duel_mjcf


def test_unitree_source_spec():
    spec = load_g1_spec(SOURCE_G1_XML)
    assert spec.dof == 29
    assert "left_hip_pitch_joint" in spec.joint_names
    assert spec.total_mass > 20
    assert len(spec.mesh_files) >= 20


def test_duel_model_loads(tmp_path):
    out = build_g1_duel_mjcf(SOURCE_G1_XML, tmp_path / "duel.xml")
    model = mujoco.MjModel.from_xml_path(str(out))
    assert model.nu == 58
    assert model.nq == 72
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_torso_link") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "blue_right_fist") >= 0
