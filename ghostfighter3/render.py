"""MuJoCo GIF and still rendering."""
from __future__ import annotations
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
import mujoco

from .config import ArenaConfig
from .env import G1CombatEnv
from .models import LoadedPolicy
from .evaluate import _act
from .shield import TorqueSafetyShield
from .constants import TORQUE_LIMITS


def render_policy_gif(policy, out_path: str | Path, arena: ArenaConfig | None = None, seed: int = 0, safety: bool = True, stress: bool = False, width: int = 640, height: int = 420, fps: int = 18, max_frames: int = 100) -> dict:
    arena = arena or ArenaConfig(max_steps=max_frames)
    env = G1CombatEnv(arena=arena, seed=seed)
    rng = np.random.default_rng(seed)
    obs = env.reset(distance=1.25 if not stress else 0.95, damage=0.2 if stress else 0.0)
    shield = TorqueSafetyShield()
    renderer = mujoco.Renderer(env.model, width=width, height=height)
    frames = []
    total = 0.0
    try:
        for step in range(arena.max_steps):
            tau = _act(policy, obs)
            if stress and rng.random() < 0.05:
                tau += rng.normal(0, 0.04, tau.shape).astype(np.float32) * TORQUE_LIMITS
            if safety:
                tau, _ = shield.filter(env, 'red', tau)
            result = env.step(tau)
            total += result.reward
            if step % 2 == 0:
                renderer.update_scene(env.data, camera=-1)
                frames.append(renderer.render().copy())
            obs = result.obs
            if result.done:
                break
    finally:
        try:
            renderer.close()
        except Exception:
            pass
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    if frames:
        imageio.mimsave(out_path, frames[:max_frames], fps=fps)
        imageio.imwrite(out_path.with_suffix('.png'), frames[min(len(frames)-1, max(0, len(frames)//3))])
    return {'frames': len(frames), 'return': float(total), 'final_red_health': float(env.health['red']), 'final_blue_health': float(env.health['blue']), 'red_hits': int(env.hits['red']), 'blue_hits': int(env.hits['blue'])}


def render_policy_trace_gif(policy, out_path: str | Path, arena: ArenaConfig | None = None, seed: int = 0, safety: bool = True, stress: bool = False, width: int = 640, height: int = 420, fps: int = 18, max_frames: int = 100) -> dict:
    """Render a MuJoCo rollout without using OpenGL.

    This fallback uses MuJoCo state and site positions, then draws a top-down
    tactical trace with Pillow. It avoids headless OpenGL/EGL failures while
    still showing the actual MuJoCo rollout state, health, contacts, and ring
    positions.
    """
    from PIL import Image, ImageDraw

    arena = arena or ArenaConfig(max_steps=max_frames)
    env = G1CombatEnv(arena=arena, seed=seed)
    rng = np.random.default_rng(seed)
    obs = env.reset(distance=1.25 if not stress else 0.95, damage=0.2 if stress else 0.0)
    shield = TorqueSafetyShield()
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    total = 0.0

    margin = 46
    sx = (width - 2 * margin) / (2 * arena.half_extent)
    sy = (height - 2 * margin) / (2 * arena.half_extent)
    scale = min(sx, sy)
    cx, cy = width / 2.0, height / 2.0 + 8

    def xy(p):
        return (cx + float(p[0]) * scale, cy - float(p[1]) * scale)

    def draw_robot(draw, team: str, fill: tuple[int, int, int], outline: tuple[int, int, int]):
        root = env.root_pos(team)
        torso = env.data.site_xpos[env.site_ids[team]['torso']]
        head = env.data.site_xpos[env.site_ids[team]['head']]
        lf = env.data.site_xpos[env.site_ids[team]['left_fist']]
        rf = env.data.site_xpos[env.site_ids[team]['right_fist']]
        pts = [root, torso, head, lf, rf]
        rxy, txy, hxy, lfxy, rfxy = [xy(p) for p in pts]
        for a, b in [(rxy, txy), (txy, hxy), (txy, lfxy), (txy, rfxy)]:
            draw.line([a, b], fill=outline, width=3)
        for pt, rad in [(rxy, 7), (txy, 8), (hxy, 6), (lfxy, 5), (rfxy, 5)]:
            draw.ellipse([pt[0]-rad, pt[1]-rad, pt[0]+rad, pt[1]+rad], fill=fill, outline=outline, width=2)

    for step in range(arena.max_steps):
        tau = _act(policy, obs)
        if stress and rng.random() < 0.05:
            tau += rng.normal(0, 0.04, tau.shape).astype(np.float32) * TORQUE_LIMITS
        if safety:
            tau, _ = shield.filter(env, 'red', tau)
        result = env.step(tau)
        total += result.reward
        obs = result.obs
        if step % 1 == 0:
            img = Image.new('RGB', (width, height), (245, 245, 245))
            draw = ImageDraw.Draw(img)
            # Arena.
            x0, y0 = xy((-arena.half_extent, arena.half_extent, 0))
            x1, y1 = xy((arena.half_extent, -arena.half_extent, 0))
            draw.rectangle([x0, y0, x1, y1], outline=(20, 20, 20), width=3)
            draw.line([xy((-arena.half_extent, 0, 0)), xy((arena.half_extent, 0, 0))], fill=(180, 180, 180), width=1)
            draw.line([xy((0, -arena.half_extent, 0)), xy((0, arena.half_extent, 0))], fill=(180, 180, 180), width=1)
            draw_robot(draw, 'red', (210, 40, 40), (90, 20, 20))
            draw_robot(draw, 'blue', (40, 90, 210), (20, 35, 95))
            # Health bars and metadata.
            bar_w = 220
            red_w = int(bar_w * max(0.0, min(1.0, env.health['red'] / 100.0)))
            blue_w = int(bar_w * max(0.0, min(1.0, env.health['blue'] / 100.0)))
            draw.rectangle([30, 20, 30 + bar_w, 32], outline=(90, 20, 20))
            draw.rectangle([30, 20, 30 + red_w, 32], fill=(210, 40, 40))
            draw.rectangle([width - 30 - bar_w, 20, width - 30, 32], outline=(20, 35, 95))
            draw.rectangle([width - 30 - blue_w, 20, width - 30, 32], fill=(40, 90, 210))
            draw.text((30, 36), f"red hits {env.hits['red']} | H {env.health['red']:.1f}", fill=(40, 40, 40))
            draw.text((width - 30 - bar_w, 36), f"blue hits {env.hits['blue']} | H {env.health['blue']:.1f}", fill=(40, 40, 40))
            draw.text((width/2 - 70, 18), f"step {step+1} | {'stress' if stress else 'nominal'}", fill=(40, 40, 40))
            frames.append(img)
        if result.done or len(frames) >= max_frames:
            break
    if frames:
        imageio.mimsave(out_path, frames, fps=fps)
        frames[min(len(frames)-1, max(0, len(frames)//3))].save(out_path.with_suffix('.png'))
    return {'frames': len(frames), 'return': float(total), 'final_red_health': float(env.health['red']), 'final_blue_health': float(env.health['blue']), 'red_hits': int(env.hits['red']), 'blue_hits': int(env.hits['blue']), 'renderer': 'mujoco_state_pillow_trace'}
