import os
import pytest
pytest.importorskip('mujoco')
if os.environ.get('RUN_MUJOCO_TESTS') != '1':
    pytest.skip('set RUN_MUJOCO_TESTS=1 to run MuJoCo integration tests', allow_module_level=True)
from pathlib import Path
import mujoco
from ghostfighter3.mjcf_builder import build_g1_duel_mjcf, write_model_manifest
from ghostfighter3.config import SOURCE_G1_XML, ArenaConfig


def test_duel_model_compiles(tmp_path: Path):
    xml = build_g1_duel_mjcf(SOURCE_G1_XML, tmp_path / 'duel.xml', ArenaConfig(max_steps=4))
    model = mujoco.MjModel.from_xml_path(str(xml))
    assert model.nu == 58
    assert model.nq > 60
    manifest = write_model_manifest(SOURCE_G1_XML, tmp_path / 'manifest.json')
    assert manifest.exists()
