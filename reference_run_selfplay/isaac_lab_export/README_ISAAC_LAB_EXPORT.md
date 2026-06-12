# GhostFighter 3 Isaac Lab export

This folder contains a concrete task contract for running GhostFighter 3 in an
Isaac Lab installation. Isaac Lab is not a lightweight pip dependency, so the
main repository keeps the tested Torch vectorized backend as the default.

Files:

- `ghostfighter3_isaac_lab_task/g1_duel_env_cfg.py`: task constants, reward contract, action/observation contract, and domain-randomization ranges.
- `isaac_lab_export_manifest.json`: generated paths and metadata.

Suggested run pattern inside an Isaac Lab environment:

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
python -c "from ghostfighter3_isaac_lab_task.g1_duel_env_cfg import GhostFighterIsaacTaskSpec; print(GhostFighterIsaacTaskSpec())"
```

Then register the task in your Isaac Lab extension and launch with your chosen RL backend, for example rsl_rl or skrl. The policy checkpoint can be copied back into GhostFighter 3 and validated in MuJoCo with:

```bash
python -m ghostfighter3.cli eval-selfplay --out runs/gf3_selfplay --policy runs/gf3_selfplay/models/selfplay_best.pt --stress
```
