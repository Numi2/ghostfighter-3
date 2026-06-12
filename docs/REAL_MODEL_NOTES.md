# Real model notes

The source model is the Unitree G1 29-DoF revision 1.0 MJCF in `assets/unitree_g1/g1_29dof_rev_1_0.xml`.

The repository does not bundle the large STL mesh files. Instead, GhostFighter 3 generates a primitive collision LOD from the real MJCF. This allows the simulation, training, and tests to run in a compact environment while preserving the core robot structure.

For high-fidelity visual rendering, run:

```bash
python scripts/fetch_unitree_g1_assets.py
```

Then use the official source MJCF with the downloaded `meshes/` directory in a MuJoCo viewer, or extend `mjcf_builder.py` to keep visual mesh geoms while retaining procedural collision geoms.
