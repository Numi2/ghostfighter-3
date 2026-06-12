# GhostFighter 3 Reference Run

## Model

Real-structure Unitree G1 29-DoF duel model generated from the bundled Unitree MJCF.

- Source model: `g1_29dof_rev_1_0`
- DoF: `29`
- MJCF inertial mass: `33.341142` kg

## Dataset

```json
{
  "samples": 840,
  "obs_dim": 141,
  "action_dim": 29,
  "action_abs_mean_nm": 1.70283043384552,
  "action_abs_max_nm": 12.660465240478516,
  "styles": {
    "pressure": 210,
    "counter": 210,
    "evasive": 210,
    "bully": 210
  }
}
```

## Training

```json
{
  "epochs": 8,
  "final_mse_norm_torque": 0.004550318038534551,
  "loss_history": [
    0.07469580139787424,
    0.01964838503017312,
    0.014658581084083943,
    0.008674748942610763,
    0.0070430244762627854,
    0.006393065964359613,
    0.00544009752837675,
    0.004550318038534551
  ],
  "samples": 840
}
```

## Evaluation

```json
{
  "raw": {
    "episodes": 4,
    "mean_return": 1.0500000000000005,
    "red_fall_rate": 0.0,
    "blue_fall_rate": 0.0,
    "mean_red_health": 100.0,
    "mean_blue_health": 100.0,
    "mean_red_hits": 0.0,
    "shield_rejected_fraction_mean": 0.0
  },
  "shield": {
    "episodes": 4,
    "mean_return": 1.0254906005946727,
    "red_fall_rate": 0.0,
    "blue_fall_rate": 0.0,
    "mean_red_health": 99.788712074092,
    "mean_blue_health": 100.0,
    "mean_red_hits": 0.0,
    "shield_rejected_fraction_mean": 0.001354679802955665
  },
  "raw_stress": {
    "episodes": 4,
    "mean_return": -5.892231741806655,
    "red_fall_rate": 0.0,
    "blue_fall_rate": 0.0,
    "mean_red_health": 75.0,
    "mean_blue_health": 99.7801732876211,
    "mean_red_hits": 0.5,
    "shield_rejected_fraction_mean": 0.0
  },
  "shield_stress": {
    "episodes": 4,
    "mean_return": -5.940673450141042,
    "red_fall_rate": 0.0,
    "blue_fall_rate": 0.0,
    "mean_red_health": 73.81103608361511,
    "mean_blue_health": 99.04659483231596,
    "mean_red_hits": 1.75,
    "shield_rejected_fraction_mean": 0.023645320197044333
  }
}
```

## Render

```json
{
  "frames": 35,
  "return": -4.550000000000001,
  "final_red_health": 80.0,
  "final_blue_health": 100.0,
  "red_hits": 0,
  "blue_hits": 0
}
```

Boundary: this is a MuJoCo research stack and deployment shell, not a certified hardware controller. Physical use still requires system identification, hardware-in-the-loop tests, independent E-stop, thermal/current calibration, and supervised low-torque dry-runs.