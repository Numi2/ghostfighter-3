from pathlib import Path

from ghostfighter3.isaac_lab_bridge import write_isaac_lab_export
from ghostfighter3.domain_randomization import DomainRandomizationConfig


def test_isaac_lab_export_writes_task(tmp_path: Path):
    dummy = tmp_path / 'duel.xml'
    dummy.write_text('<mujoco/>', encoding='utf-8')
    result = write_isaac_lab_export(tmp_path / 'isaac', dummy, DomainRandomizationConfig())
    assert Path(result['config_py']).exists()
    assert Path(result['manifest']).exists()
    text = Path(result['config_py']).read_text(encoding='utf-8')
    assert 'GhostFighterIsaacTaskSpec' in text
    assert 'ACTION_DIM_PER_ROBOT = 29' in text
