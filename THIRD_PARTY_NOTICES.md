# Third-party notices

This project includes `assets/unitree_g1/g1_29dof_rev_1_0.xml`, copied from Unitree Robotics' `unitree_ros` repository. The included upstream license notice is stored at `assets/unitree_g1/LICENSE.unitree_ros.txt`.

The generated duel model is produced from that source file and preserves the G1 joint tree, inertial elements, joint limits, and actuator force ranges. It replaces mesh visual/collision geoms with procedural primitives so this repository remains runnable without bundling the large STL mesh set.

Use `scripts/fetch_unitree_g1_assets.py` to fetch the STL assets from Unitree's repository when network access is available.
