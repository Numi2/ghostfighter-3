# Safety case

GhostFighter 3 is not safe to deploy directly on a physical humanoid.

Minimum gates before hardware:

1. Verify MJCF joint order against the physical Unitree G1 low-level command order.
2. Calibrate torque/current conversion and confirm torque limits per firmware mode.
3. Add independent E-stop outside the policy process.
4. Run the policy through hardware-in-the-loop with motors disabled.
5. Run single-joint low-current tests before full-body tests.
6. Add thermal, current, velocity, joint-limit, and body-fall monitors outside the learned policy.
7. Start with fixed support or fall-arrest rigging.
8. Prohibit human contact during early tests.

The included shield is a research implementation. It is not a substitute for independent safety hardware.
