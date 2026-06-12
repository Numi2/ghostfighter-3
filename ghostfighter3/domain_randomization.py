"""Domain randomization for Unitree G1 combat learning.

The module is intentionally independent of MuJoCo and Isaac Lab so the same
randomization contract can be used by the fast vectorized backend, MuJoCo
validation, and the Isaac Lab bridge configs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
from typing import Any

import numpy as np
import torch


RangeF = tuple[float, float]
RangeI = tuple[int, int]


@dataclass(frozen=True)
class DomainRandomizationConfig:
    """Parameter ranges sampled per episode/environment.

    The fields cover the sim-to-real gap terms that matter most for legged and
    humanoid policies: body parameters, actuator parameters, contact parameters,
    latency/noise, terrain, and unmodeled disturbances.
    """

    enabled: bool = True
    mass_scale: RangeF = (0.85, 1.15)
    inertia_scale: RangeF = (0.75, 1.30)
    static_friction: RangeF = (0.45, 1.45)
    dynamic_friction: RangeF = (0.35, 1.20)
    floor_compliance: RangeF = (0.0, 0.035)
    latency_steps: RangeI = (0, 5)
    actuator_delay_steps: RangeI = (0, 4)
    motor_strength: RangeF = (0.70, 1.20)
    joint_damping_scale: RangeF = (0.55, 1.85)
    imu_noise_std: RangeF = (0.0, 0.045)
    encoder_noise_std: RangeF = (0.0, 0.018)
    contact_restitution: RangeF = (0.00, 0.28)
    battery_voltage_scale: RangeF = (0.76, 1.06)
    thermal_limit_scale: RangeF = (0.62, 1.12)
    terrain_slope_x: RangeF = (-0.045, 0.045)
    terrain_slope_y: RangeF = (-0.045, 0.045)
    terrain_roughness: RangeF = (0.0, 0.045)
    external_push_probability: float = 0.018
    external_push_force: RangeF = (0.0, 85.0)
    observation_dropout_probability: float = 0.003

    def scaled(self, progress: float) -> "DomainRandomizationConfig":
        """Return a curriculum-scaled copy.

        progress=0 gives near-nominal domains; progress=1 gives full ranges.
        This is useful for adversarial curricula where heavy randomization is
        introduced after basic balance is learned.
        """
        p = float(np.clip(progress, 0.0, 1.0))

        def sf(r: RangeF, nominal: float = 1.0) -> RangeF:
            lo, hi = r
            return (nominal + (lo - nominal) * p, nominal + (hi - nominal) * p)

        def sz(r: RangeF) -> RangeF:
            return (r[0] * p, r[1] * p)

        def si(r: RangeI) -> RangeI:
            return (0, max(0, int(round(r[1] * p))))

        return DomainRandomizationConfig(
            enabled=self.enabled,
            mass_scale=sf(self.mass_scale),
            inertia_scale=sf(self.inertia_scale),
            static_friction=sf(self.static_friction),
            dynamic_friction=sf(self.dynamic_friction),
            floor_compliance=sz(self.floor_compliance),
            latency_steps=si(self.latency_steps),
            actuator_delay_steps=si(self.actuator_delay_steps),
            motor_strength=sf(self.motor_strength),
            joint_damping_scale=sf(self.joint_damping_scale),
            imu_noise_std=sz(self.imu_noise_std),
            encoder_noise_std=sz(self.encoder_noise_std),
            contact_restitution=sz(self.contact_restitution),
            battery_voltage_scale=sf(self.battery_voltage_scale),
            thermal_limit_scale=sf(self.thermal_limit_scale),
            terrain_slope_x=sz(self.terrain_slope_x),
            terrain_slope_y=sz(self.terrain_slope_y),
            terrain_roughness=sz(self.terrain_roughness),
            external_push_probability=self.external_push_probability * p,
            external_push_force=sz(self.external_push_force),
            observation_dropout_probability=self.observation_dropout_probability * p,
        )


@dataclass
class DomainSample:
    mass_scale: float
    inertia_scale: float
    static_friction: float
    dynamic_friction: float
    floor_compliance: float
    latency_steps: int
    actuator_delay_steps: int
    motor_strength: float
    joint_damping_scale: float
    imu_noise_std: float
    encoder_noise_std: float
    contact_restitution: float
    battery_voltage_scale: float
    thermal_limit_scale: float
    terrain_slope_x: float
    terrain_slope_y: float
    terrain_roughness: float
    external_push_probability: float
    external_push_force: float
    observation_dropout_probability: float

    @property
    def torque_scale(self) -> float:
        return float(self.motor_strength * self.battery_voltage_scale)

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


def _uniform_np(rng: np.random.Generator, bounds: RangeF) -> float:
    return float(rng.uniform(float(bounds[0]), float(bounds[1])))


def _randint_np(rng: np.random.Generator, bounds: RangeI) -> int:
    lo, hi = int(bounds[0]), int(bounds[1])
    if hi <= lo:
        return lo
    return int(rng.integers(lo, hi + 1))


def sample_np(cfg: DomainRandomizationConfig | None, rng: np.random.Generator) -> DomainSample:
    if cfg is None or not cfg.enabled:
        cfg = DomainRandomizationConfig(enabled=False).scaled(0.0)
    return DomainSample(
        mass_scale=_uniform_np(rng, cfg.mass_scale),
        inertia_scale=_uniform_np(rng, cfg.inertia_scale),
        static_friction=_uniform_np(rng, cfg.static_friction),
        dynamic_friction=_uniform_np(rng, cfg.dynamic_friction),
        floor_compliance=_uniform_np(rng, cfg.floor_compliance),
        latency_steps=_randint_np(rng, cfg.latency_steps),
        actuator_delay_steps=_randint_np(rng, cfg.actuator_delay_steps),
        motor_strength=_uniform_np(rng, cfg.motor_strength),
        joint_damping_scale=_uniform_np(rng, cfg.joint_damping_scale),
        imu_noise_std=_uniform_np(rng, cfg.imu_noise_std),
        encoder_noise_std=_uniform_np(rng, cfg.encoder_noise_std),
        contact_restitution=_uniform_np(rng, cfg.contact_restitution),
        battery_voltage_scale=_uniform_np(rng, cfg.battery_voltage_scale),
        thermal_limit_scale=_uniform_np(rng, cfg.thermal_limit_scale),
        terrain_slope_x=_uniform_np(rng, cfg.terrain_slope_x),
        terrain_slope_y=_uniform_np(rng, cfg.terrain_slope_y),
        terrain_roughness=_uniform_np(rng, cfg.terrain_roughness),
        external_push_probability=float(cfg.external_push_probability),
        external_push_force=_uniform_np(rng, cfg.external_push_force),
        observation_dropout_probability=float(cfg.observation_dropout_probability),
    )


def sample_torch(cfg: DomainRandomizationConfig | None, n: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    if cfg is None or not cfg.enabled:
        cfg = DomainRandomizationConfig(enabled=False).scaled(0.0)
    device = torch.device(device)

    def uf(bounds: RangeF) -> torch.Tensor:
        lo, hi = float(bounds[0]), float(bounds[1])
        return lo + (hi - lo) * torch.rand(n, device=device)

    def ui(bounds: RangeI) -> torch.Tensor:
        lo, hi = int(bounds[0]), int(bounds[1])
        if hi <= lo:
            return torch.full((n,), lo, dtype=torch.long, device=device)
        return torch.randint(lo, hi + 1, (n,), dtype=torch.long, device=device)

    out = {
        "mass_scale": uf(cfg.mass_scale),
        "inertia_scale": uf(cfg.inertia_scale),
        "static_friction": uf(cfg.static_friction),
        "dynamic_friction": uf(cfg.dynamic_friction),
        "floor_compliance": uf(cfg.floor_compliance),
        "latency_steps": ui(cfg.latency_steps),
        "actuator_delay_steps": ui(cfg.actuator_delay_steps),
        "motor_strength": uf(cfg.motor_strength),
        "joint_damping_scale": uf(cfg.joint_damping_scale),
        "imu_noise_std": uf(cfg.imu_noise_std),
        "encoder_noise_std": uf(cfg.encoder_noise_std),
        "contact_restitution": uf(cfg.contact_restitution),
        "battery_voltage_scale": uf(cfg.battery_voltage_scale),
        "thermal_limit_scale": uf(cfg.thermal_limit_scale),
        "terrain_slope_x": uf(cfg.terrain_slope_x),
        "terrain_slope_y": uf(cfg.terrain_slope_y),
        "terrain_roughness": uf(cfg.terrain_roughness),
        "external_push_probability": torch.full((n,), float(cfg.external_push_probability), device=device),
        "external_push_force": uf(cfg.external_push_force),
        "observation_dropout_probability": torch.full((n,), float(cfg.observation_dropout_probability), device=device),
    }
    out["torque_scale"] = out["motor_strength"] * out["battery_voltage_scale"]
    return out


def write_domain_config(path: str | Path, cfg: DomainRandomizationConfig) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return path


def describe_domain_config(cfg: DomainRandomizationConfig) -> dict[str, Any]:
    d = asdict(cfg)
    d["randomized_terms"] = [k for k in d if k != "enabled"]
    return d
