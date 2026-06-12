"""Fetch official Unitree ROS assets for full visual meshes.

The repository already includes the lightweight Unitree G1 MJCF needed for CI.
Run this script from a network-enabled machine to clone the full Unitree asset
repository, including STL meshes.
"""
from __future__ import annotations
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'assets' / 'third_party' / 'unitree_ros'
URL = 'https://github.com/unitreerobotics/unitree_ros.git'


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        subprocess.check_call(['git', '-C', str(DEST), 'pull', '--ff-only'])
    else:
        subprocess.check_call(['git', 'clone', '--depth', '1', URL, str(DEST)])
    print(DEST / 'robots' / 'g1_description')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
