import numpy as np
import torch

from ghostfighter3.domain_randomization import DomainRandomizationConfig, sample_np, sample_torch


def test_domain_randomization_samples_required_terms():
    cfg = DomainRandomizationConfig()
    s = sample_np(cfg, np.random.default_rng(0))
    assert 0.7 <= s.motor_strength <= 1.2
    assert 0 <= s.actuator_delay_steps <= 4
    assert 0.76 <= s.battery_voltage_scale <= 1.06
    assert s.torque_scale == s.motor_strength * s.battery_voltage_scale


def test_torch_domain_randomization_shapes():
    out = sample_torch(DomainRandomizationConfig(), 7, torch.device('cpu'))
    for key in ['mass_scale', 'inertia_scale', 'static_friction', 'latency_steps', 'motor_strength', 'terrain_roughness', 'torque_scale']:
        assert key in out
        assert out[key].shape == (7,)
