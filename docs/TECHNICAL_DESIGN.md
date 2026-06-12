# Technical design

GhostFighter 3 uses the Unitree G1 29-DoF MJCF as the real-world robot source. The generated duel model keeps the original body tree, free joint, inertial blocks, hinge axes, joint ranges, and actuator force ranges. It removes visual mesh geoms and replaces them with stable primitive collision bodies for repeatable CI and artifact-sized distribution.

The control loop is raw torque. The policy observes both robots' normalized joint positions, joint velocities, own floating-base pose and velocity, relative opponent pose and velocity, health, ring margin, and phase. The action is a 29-dimensional torque vector in Newton-meters for the red G1. The blue G1 can be controlled by the same policy or by a scripted torque teacher.

Training is behavior cloning from torque teachers. The teachers are not high-level action scripts; they output torque through a PD target-posture layer and balance reflexes. The learned network outputs normalized torques, then the runtime converts them to official actuator force ranges.

The torque shield is separate from the policy. It clips force ranges, enforces torque-rate limits, rejects motion into joint-limit margins, blends toward neutral recovery under fall risk, and applies thermal derating. This separation is intentional because learned combat behavior and hardware-safety constraints should remain independently auditable.

The stress evaluation introduces low initial health, spawn distance pressure, and velocity disturbances. The run reports raw versus shielded performance so the effect of the safety layer is measurable.
