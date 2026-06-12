
from pathlib import Path
import json
from ghostfighter3.isaac_lab_bridge import write_isaac_lab_bridge, write_rollout_scale_presets


def test_isaac_bridge_writes_manifests(tmp_path: Path):
    res = write_isaac_lab_bridge(tmp_path)
    assert Path(res['manifest']).exists()
    m = json.loads(Path(res['manifest']).read_text())
    assert m['action_dim_per_robot'] == 29
    presets = write_rollout_scale_presets(tmp_path)
    assert json.loads(presets.read_text())['hundred_million_gpu_cluster']['target_steps'] == 100_000_000
