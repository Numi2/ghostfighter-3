# Isaac Lab Bridge

GhostFighter 3 includes a tested Torch vectorized backend and a MuJoCo validation backend. It also exports a concrete Isaac Lab task package for teams that want GPU PhysX rollout scale.

Generate the export:

```bash
python -m ghostfighter3.cli isaac-export --out runs/gf3_million --isaac-num-envs 8192
```

The export contains:

- `ghostfighter3_isaac_lab_task/g1_duel_env_cfg.py`
- `isaac_lab_export_manifest.json`
- `README_ISAAC_LAB_EXPORT.md`

The generated config preserves:

- two Unitree G1 robots
- 29 raw torque actions per robot
- 58 total duel actions
- the GhostFighter observation contract
- role-conditioned reward contract
- domain-randomization ranges

The project does not vendor Isaac Lab. Isaac Lab should be installed with Isaac Sim on the target machine. Policies trained in Isaac Lab should be exported to PyTorch/ONNX, then validated through the MuJoCo `eval-selfplay` path before any physical use is considered.
