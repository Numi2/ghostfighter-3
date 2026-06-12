"""Lightweight GIF renderer for population self-play policies.

This renderer uses the vectorized training backend, not MuJoCo's OpenGL path.
It intentionally uses Pillow rather than matplotlib so reference runs remain
small and deterministic in headless environments.
"""
from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
import torch

from .config import ArenaConfig
from .domain_randomization import DomainRandomizationConfig
from .selfplay import SelfPlayActorCritic, SelfPlayLoadedPolicy
from .vectorized_backend import VectorizedG1CombatEnv


def _actor(policy: SelfPlayLoadedPolicy | SelfPlayActorCritic) -> SelfPlayActorCritic:
    return policy.policy if isinstance(policy, SelfPlayLoadedPolicy) else policy


def _map_xy(x: float, y: float, half_extent: float, w: int, h: int) -> tuple[int, int]:
    pad = 44
    sx = (x + half_extent) / (2 * half_extent)
    sy = (y + half_extent) / (2 * half_extent)
    px = int(pad + sx * (w - 2 * pad))
    py = int(h - pad - sy * (h - 2 * pad))
    return px, py


@torch.no_grad()
def render_selfplay_vectorized_gif(
    red_policy: SelfPlayLoadedPolicy | SelfPlayActorCritic,
    blue_policy: SelfPlayLoadedPolicy | SelfPlayActorCritic,
    out_path: str | Path,
    arena: ArenaConfig | None = None,
    seed: int = 0,
    steps: int = 90,
    fps: int = 12,
    domain_randomization: bool = True,
) -> dict[str, float | int | str | bool]:
    arena = arena or ArenaConfig(max_steps=steps)
    domain = DomainRandomizationConfig() if domain_randomization else DomainRandomizationConfig(enabled=False).scaled(0.0)
    red = _actor(red_policy).cpu().eval()
    blue = _actor(blue_policy).cpu().eval()
    env = VectorizedG1CombatEnv(num_envs=1, arena=arena, device='cpu', seed=seed, domain_randomization=domain)
    env.reset(role_red=getattr(red, 'role', 'striker'), role_blue=getattr(blue, 'role', 'defender'), progress=1.0)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    final = None
    w, h = 640, 480
    pad = 44
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    for t in range(int(steps)):
        obs_r = env.observe('red')
        obs_b = env.observe('blue')
        ar, _lpr, _vr = red.act(obs_r, deterministic=True)
        ab, _lpb, _vb = blue.act(obs_b, deterministic=True)
        final = env.step(ar, ab, red_role=getattr(red, 'role', 'striker'), blue_role=getattr(blue, 'role', 'defender'))
        if t % 2 == 0 or bool(final.done.item()):
            im = Image.new('RGB', (w, h), (250, 250, 250))
            draw = ImageDraw.Draw(im)
            draw.rectangle([pad, pad, w - pad, h - pad], outline=(25, 25, 25), width=3)
            # Arena centerlines.
            draw.line([w // 2, pad, w // 2, h - pad], fill=(220, 220, 220), width=1)
            draw.line([pad, h // 2, w - pad, h // 2], fill=(220, 220, 220), width=1)
            rr = env.root_red[0].detach().cpu().numpy(); rb = env.root_blue[0].detach().cpu().numpy()
            rx, ry = _map_xy(float(rr[0]), float(rr[1]), arena.half_extent, w, h)
            bx, by = _map_xy(float(rb[0]), float(rb[1]), arena.half_extent, w, h)
            draw.line([rx, ry, bx, by], fill=(110, 110, 110), width=1)
            draw.ellipse([rx - 16, ry - 16, rx + 16, ry + 16], fill=(190, 45, 45), outline=(0, 0, 0), width=2)
            draw.rectangle([bx - 16, by - 16, bx + 16, by + 16], fill=(55, 85, 195), outline=(0, 0, 0), width=2)
            lines = [
                f"GhostFighter 3 self-play duel | step {t}",
                f"red {getattr(red, 'role', 'policy')} health {float(env.health_red[0]):.1f} hits {int(env.hits_red[0].item())} upright {float(env.upright_red[0]):.2f}",
                f"blue {getattr(blue, 'role', 'policy')} health {float(env.health_blue[0]):.1f} hits {int(env.hits_blue[0].item())} upright {float(env.upright_blue[0]):.2f}",
            ]
            y = 10
            for line in lines:
                draw.text((10, y), line, fill=(0, 0, 0), font=font)
                y += 16
            frames.append(im)
        if bool(final.done.item()):
            break
    if frames:
        imageio.mimsave(out_path, frames, fps=fps)
        imageio.imwrite(out_path.with_suffix('.png'), frames[min(len(frames) - 1, max(0, len(frames) // 2))])
    return {
        'frames': int(len(frames)),
        'steps': int(env.steps[0].item()),
        'red_role': getattr(red, 'role', 'unknown'),
        'blue_role': getattr(blue, 'role', 'unknown'),
        'red_health': float(env.health_red[0].item()),
        'blue_health': float(env.health_blue[0].item()),
        'red_hits': int(env.hits_red[0].item()),
        'blue_hits': int(env.hits_blue[0].item()),
        'red_fell': bool(final.info['red_fell'][0].item()) if final is not None else False,
        'blue_fell': bool(final.info['blue_fell'][0].item()) if final is not None else False,
        'renderer': 'VectorizedG1CombatEnv Pillow top-down renderer',
    }
