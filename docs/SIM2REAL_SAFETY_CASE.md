# Sim-to-real safety case

GhostFighter 3 stops at a deployment shell. It does not claim that a learned policy can be sent directly to physical hardware.

Required steps before physical deployment:

1. Confirm the exact robot variant, motor IDs, gear ratios, torque/current mapping, firmware mode, and SDK command contract.
2. Run system identification for mass, damping, friction, motor lag, and joint limits on the physical unit.
3. Replace simulation torque ranges with platform-calibrated current and thermal envelopes.
4. Add an independent process-level E-stop that does not depend on Python or policy code.
5. Run hardware-in-the-loop tests with motors disabled, then low-torque dry-runs, then tethered balance tests.
6. Validate contact envelopes with padded targets before any robot-on-robot contact.
7. Keep the safety shield outside the policy process so a model failure cannot bypass torque, rate, or joint-limit constraints.

The included shield is a research implementation of these ideas. It is not a certification artifact.
