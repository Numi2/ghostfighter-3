# GhostFighter 3 Self-Play Reference Run

This run validates the upgraded path: Unitree G1 model generation, population self-play, domain randomization, MuJoCo validation, Isaac Lab export, and a headless self-play demo renderer.

## Key result

- Best role: `striker`
- Total vectorized policy steps in reference run: `20480`
- Population updates: `10`
- Throughput: `1956.2` steps/s on `cpu`
- Domain randomization terms: `20`
- MuJoCo shield stress fall rate: `0.0`
- Tests: `11 passed, 7 skipped`

## Final Elo

- striker: 1056.70
- defender: 994.20
- recovery_specialist: 984.35
- stabilizer: 982.86
- evasive_mover: 981.88

## MuJoCo validation summaries

```json
{
  "selfplay_raw": {
    "episodes": 3,
    "mean_return": 0.9000000000000007,
    "red_fall_rate": 0.0,
    "blue_fall_rate": 0.0,
    "mean_red_health": 100.0,
    "mean_blue_health": 100.0,
    "mean_red_hits": 0.0,
    "shield_rejected_fraction_mean": 0.0
  },
  "selfplay_shield": {
    "episodes": 3,
    "mean_return": 0.9829817251678313,
    "red_fall_rate": 0.0,
    "blue_fall_rate": 0.0,
    "mean_red_health": 100.0,
    "mean_blue_health": 99.4007581331303,
    "mean_red_hits": 1.3333333333333333,
    "shield_rejected_fraction_mean": 0.016666666666666663
  },
  "selfplay_raw_stress": {
    "episodes": 3,
    "mean_return": -4.850941000522291,
    "red_fall_rate": 0.0,
    "blue_fall_rate": 0.0,
    "mean_red_health": 74.70800598792671,
    "mean_blue_health": 97.91462824415699,
    "mean_red_hits": 4.0,
    "shield_rejected_fraction_mean": 0.0
  },
  "selfplay_shield_stress": {
    "episodes": 3,
    "mean_return": -4.774714975679381,
    "red_fall_rate": 0.0,
    "blue_fall_rate": 0.0,
    "mean_red_health": 74.2594444796271,
    "mean_blue_health": 97.34864949157212,
    "mean_red_hits": 4.333333333333333,
    "shield_rejected_fraction_mean": 0.06130268199233718
  }
}
```

## Rollout scale

```json
{
  "backend": "VectorizedG1CombatEnv",
  "device": "cpu",
  "num_envs": 64,
  "horizon": 32,
  "roles": [
    "striker",
    "defender",
    "stabilizer",
    "evasive_mover",
    "recovery_specialist"
  ],
  "generations_completed": 2,
  "policy_updates": 10,
  "total_vectorized_policy_steps": 20480,
  "elapsed_seconds": 10.469330549240112,
  "throughput_steps_per_second": 1956.1900260648933,
  "domain_randomization": {
    "enabled": true,
    "mass_scale": [
      0.85,
      1.15
    ],
    "inertia_scale": [
      0.75,
      1.3
    ],
    "static_friction": [
      0.45,
      1.45
    ],
    "dynamic_friction": [
      0.35,
      1.2
    ],
    "floor_compliance": [
      0.0,
      0.035
    ],
    "latency_steps": [
      0,
      5
    ],
    "actuator_delay_steps": [
      0,
      4
    ],
    "motor_strength": [
      0.7,
      1.2
    ],
    "joint_damping_scale": [
      0.55,
      1.85
    ],
    "imu_noise_std": [
      0.0,
      0.045
    ],
    "encoder_noise_std": [
      0.0,
      0.018
    ],
    "contact_restitution": [
      0.0,
      0.28
    ],
    "battery_voltage_scale": [
      0.76,
      1.06
    ],
    "thermal_limit_scale": [
      0.62,
      1.12
    ],
    "terrain_slope_x": [
      -0.045,
      0.045
    ],
    "terrain_slope_y": [
      -0.045,
      0.045
    ],
    "terrain_roughness": [
      0.0,
      0.045
    ],
    "external_push_probability": 0.018,
    "external_push_force": [
      0.0,
      85.0
    ],
    "observation_dropout_probability": 0.003,
    "randomized_terms": [
      "mass_scale",
      "inertia_scale",
      "static_friction",
      "dynamic_friction",
      "floor_compliance",
      "latency_steps",
      "actuator_delay_steps",
      "motor_strength",
      "joint_damping_scale",
      "imu_noise_std",
      "encoder_noise_std",
      "contact_restitution",
      "battery_voltage_scale",
      "thermal_limit_scale",
      "terrain_slope_x",
      "terrain_slope_y",
      "terrain_roughness",
      "external_push_probability",
      "external_push_force",
      "observation_dropout_probability"
    ]
  }
}
```

## Demo renderer metrics

```json
{
  "frames": 31,
  "steps": 60,
  "red_role": "striker",
  "blue_role": "defender",
  "red_health": 100.0,
  "blue_health": 78.24609375,
  "red_hits": 51,
  "blue_hits": 0,
  "red_fell": false,
  "blue_fell": false,
  "renderer": "VectorizedG1CombatEnv Pillow top-down renderer"
}
```

## Artifacts

- `reports/selfplay_dashboard.png`
- `reports/selfplay_mujoco_validation_dashboard.png`
- `videos/ghostfighter3_selfplay_demo.gif`
- `models/selfplay_best.pt`
- `generated/domain_randomization.json`
- `generated/rollout_scale_presets.json`
- `isaac_lab_export/isaac_lab_export_manifest.json`
- `TEST_LOG.md`

## Boundary

This remains a simulation/research stack. Physical robot deployment requires platform-specific certification, HIL validation, independent E-stop, current/thermal calibration, and supervised low-torque dry-runs.