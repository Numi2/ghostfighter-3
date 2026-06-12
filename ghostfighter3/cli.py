"""Command-line interface for GhostFighter 3."""
from __future__ import annotations
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
from pathlib import Path
import json
import pandas as pd

from .config import ArenaConfig, TrainConfig, SOURCE_G1_XML
from .mjcf_builder import build_g1_duel_mjcf, write_model_manifest
from .unitree_model import load_g1_spec
from .dataset import generate_teacher_dataset, CombatDataset
from .train_bc import train_behavior_cloning
from .models import load_policy
from .evaluate import evaluate_policy, save_evaluation
from .report import make_dashboard, write_run_card
from .render import render_policy_gif, render_policy_trace_gif
from .selfplay_render import render_selfplay_vectorized_gif
from .selfplay import SelfPlayConfig, train_population_selfplay, load_selfplay_policy, make_selfplay_dashboard
from .domain_randomization import DomainRandomizationConfig, write_domain_config
from .isaac_lab_bridge import IsaacLabExportConfig, write_isaac_lab_export, isaac_lab_available, write_rollout_scale_presets


def _set_torch_threads(args) -> None:
    try:
        import torch
        torch.set_num_threads(max(1, int(getattr(args, 'torch_threads', 1))))
    except Exception:
        pass


def _arena(args) -> ArenaConfig:
    return ArenaConfig(max_steps=args.steps, frame_skip=args.frame_skip, half_extent=args.half_extent)


def _ensure_model(out: Path, arena: ArenaConfig) -> tuple[Path, dict]:
    model = out / 'generated' / 'g1_duel_primitive.xml'
    if not model.exists():
        build_g1_duel_mjcf(SOURCE_G1_XML, model, arena)
    manifest_path = out / 'generated' / 'model_manifest.json'
    if not manifest_path.exists():
        write_model_manifest(SOURCE_G1_XML, manifest_path)
    try:
        write_rollout_scale_presets(out)
    except Exception:
        pass
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except Exception:
        manifest = {}
    return model, manifest


def cmd_build_model(args) -> None:
    _set_torch_threads(args)
    arena = _arena(args)
    out = Path(args.out)
    xml = build_g1_duel_mjcf(SOURCE_G1_XML, out / 'generated' / 'g1_duel_primitive.xml', arena)
    manifest = write_model_manifest(SOURCE_G1_XML, out / 'generated' / 'model_manifest.json')
    spec = load_g1_spec(SOURCE_G1_XML)
    print(json.dumps({'duel_mjcf': str(xml), 'manifest': str(manifest), 'dof': spec.dof, 'mass': spec.total_mass}, indent=2))


def cmd_dataset(args) -> None:
    _set_torch_threads(args)
    out = Path(args.out)
    arena = _arena(args)
    model = build_g1_duel_mjcf(SOURCE_G1_XML, out / 'generated' / 'g1_duel_primitive.xml', arena)
    ds = generate_teacher_dataset(args.episodes, args.steps, args.seed, arena=arena, model_path=model)
    ds.save(out / 'data' / 'teacher_dataset.npz')
    ds.write_stats(out / 'data' / 'dataset_stats.json')
    print(json.dumps(ds.stats().__dict__, indent=2))


def cmd_train(args) -> None:
    _set_torch_threads(args)
    out = Path(args.out)
    ds_path = Path(args.dataset) if args.dataset else out / 'data' / 'teacher_dataset.npz'
    if not ds_path.exists():
        cmd_dataset(args)
    ds = CombatDataset.load(ds_path)
    cfg = TrainConfig(hidden=args.hidden, batch_size=args.batch_size, learning_rate=args.lr, epochs=args.epochs, seed=args.seed)
    res = train_behavior_cloning(ds, out / 'models', cfg)
    print(json.dumps({'policy': str(res.path), **res.metrics}, indent=2))


def cmd_eval(args) -> None:
    _set_torch_threads(args)
    out = Path(args.out)
    arena = _arena(args)
    model, _manifest = _ensure_model(out, arena)
    policy = load_policy(args.policy)
    tables = {
        'raw': evaluate_policy(policy, args.eval_episodes, arena, args.seed + 10, False, False, model),
        'shield': evaluate_policy(policy, args.eval_episodes, arena, args.seed + 20, True, False, model),
    }
    if args.stress:
        tables['raw_stress'] = evaluate_policy(policy, args.eval_episodes, arena, args.seed + 30, False, True, model)
        tables['shield_stress'] = evaluate_policy(policy, args.eval_episodes, arena, args.seed + 40, True, True, model)
    summaries = {name: save_evaluation(df, out / 'reports', name) for name, df in tables.items()}
    make_dashboard(tables, out / 'reports' / 'dashboard.png')
    print(json.dumps(summaries, indent=2))


def cmd_render(args) -> None:
    _set_torch_threads(args)
    out = Path(args.out)
    arena = _arena(args)
    _ensure_model(out, arena)
    policy = load_policy(args.policy)
    metrics = render_policy_trace_gif(policy, out / 'videos' / 'ghostfighter3_demo.gif', arena=arena, seed=args.seed, safety=args.safety, stress=args.stress)
    (out / 'reports').mkdir(parents=True, exist_ok=True)
    (out / 'reports' / 'demo_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))


def cmd_all(args) -> None:
    _set_torch_threads(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arena = _arena(args)
    model = build_g1_duel_mjcf(SOURCE_G1_XML, out / 'generated' / 'g1_duel_primitive.xml', arena)
    write_model_manifest(SOURCE_G1_XML, out / 'generated' / 'model_manifest.json')
    model_manifest = json.loads((out / 'generated' / 'model_manifest.json').read_text())
    print('[1/5] generating Unitree-G1 torque teacher dataset')
    ds = generate_teacher_dataset(args.episodes, args.steps, args.seed, arena=arena, model_path=model)
    ds.save(out / 'data' / 'teacher_dataset.npz')
    ds.write_stats(out / 'data' / 'dataset_stats.json')
    print('[2/5] training raw-torque policy')
    cfg = TrainConfig(hidden=args.hidden, batch_size=args.batch_size, learning_rate=args.lr, epochs=args.epochs, seed=args.seed)
    res = train_behavior_cloning(ds, out / 'models', cfg)
    pol = res.policy
    print('[3/5] evaluating raw/shielded policies')
    tables = {
        'raw': evaluate_policy(pol, args.eval_episodes, arena, args.seed + 10, False, False, model),
        'shield': evaluate_policy(pol, args.eval_episodes, arena, args.seed + 20, True, False, model),
    }
    if args.stress:
        tables['raw_stress'] = evaluate_policy(pol, args.eval_episodes, arena, args.seed + 30, False, True, model)
        tables['shield_stress'] = evaluate_policy(pol, args.eval_episodes, arena, args.seed + 40, True, True, model)
    summaries = {name: save_evaluation(df, out / 'reports', name) for name, df in tables.items()}
    make_dashboard(tables, out / 'reports' / 'dashboard.png')
    print('[4/5] rendering MuJoCo demo')
    render_metrics = render_policy_trace_gif(pol, out / 'videos' / 'ghostfighter3_demo.gif', arena=arena, seed=args.seed + 999, safety=True, stress=args.stress)
    (out / 'reports').mkdir(parents=True, exist_ok=True)
    (out / 'reports' / 'demo_metrics.json').write_text(json.dumps(render_metrics, indent=2), encoding='utf-8')
    print('[5/5] writing run card')
    write_run_card(out, ds.stats().__dict__, res.metrics, summaries, render_metrics, model_manifest)
    print(f'done: {out}')


def _selfplay_config_from_args(args) -> SelfPlayConfig:
    return SelfPlayConfig(
        generations=args.generations,
        num_envs=args.num_envs,
        horizon=args.horizon,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_ratio=args.clip_ratio,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        learning_rate=args.selfplay_lr,
        hidden=args.selfplay_hidden,
        seed=args.seed,
        device=args.device,
        target_steps=args.target_steps,
        eval_envs=args.eval_envs,
        eval_steps=args.eval_steps,
        domain_randomization=not args.no_domain_randomization,
    )


def cmd_selfplay(args) -> None:
    _set_torch_threads(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arena = _arena(args)
    _ensure_model(out, arena)
    cfg = _selfplay_config_from_args(args)
    result = train_population_selfplay(out, cfg, arena=ArenaConfig(max_steps=args.eval_steps, frame_skip=args.frame_skip, half_extent=args.half_extent))
    if getattr(args, 'export_isaac_lab', False):
        model, _ = _ensure_model(out, arena)
        domain = DomainRandomizationConfig() if not args.no_domain_randomization else DomainRandomizationConfig(enabled=False).scaled(0.0)
        result['isaac_lab_export'] = write_isaac_lab_export(out / 'isaac_lab_export', model, domain, IsaacLabExportConfig(num_envs=max(args.num_envs, 4096)))
    print(json.dumps(result, indent=2))


def cmd_eval_selfplay(args) -> None:
    _set_torch_threads(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arena = _arena(args)
    model, _manifest = _ensure_model(out, arena)
    policy = load_selfplay_policy(args.policy, device=args.device or 'cpu')
    tables = {
        'selfplay_raw': evaluate_policy(policy, args.eval_episodes, arena, args.seed + 110, False, False, model),
        'selfplay_shield': evaluate_policy(policy, args.eval_episodes, arena, args.seed + 120, True, False, model),
    }
    if args.stress:
        tables['selfplay_raw_stress'] = evaluate_policy(policy, args.eval_episodes, arena, args.seed + 130, False, True, model)
        tables['selfplay_shield_stress'] = evaluate_policy(policy, args.eval_episodes, arena, args.seed + 140, True, True, model)
    summaries = {name: save_evaluation(df, out / 'reports', name) for name, df in tables.items()}
    make_dashboard(tables, out / 'reports' / 'selfplay_mujoco_validation_dashboard.png')
    print(json.dumps(summaries, indent=2))


def cmd_render_selfplay(args) -> None:
    _set_torch_threads(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arena = _arena(args)
    _ensure_model(out, arena)
    policy = load_selfplay_policy(args.policy, device=args.device or 'cpu')
    metrics = render_policy_trace_gif(policy, out / 'videos' / 'ghostfighter3_selfplay_demo.gif', arena=arena, seed=args.seed, safety=args.safety, stress=args.stress, max_frames=min(args.steps, 100))
    (out / 'reports').mkdir(parents=True, exist_ok=True)
    (out / 'reports' / 'selfplay_demo_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))


def cmd_selfplay_all(args) -> None:
    _set_torch_threads(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arena = _arena(args)
    model, manifest = _ensure_model(out, arena)
    print('[1/5] population self-play in vectorized Unitree-G1 torque backend')
    cfg = _selfplay_config_from_args(args)
    sp_result = train_population_selfplay(out, cfg, arena=ArenaConfig(max_steps=args.eval_steps, frame_skip=args.frame_skip, half_extent=args.half_extent))
    best_policy = out / sp_result['manifest']['best_policy']
    policy = load_selfplay_policy(best_policy, device=args.device or 'cpu')
    print('[2/5] MuJoCo validation of self-play champion')
    tables = {
        'selfplay_raw': evaluate_policy(policy, args.eval_episodes, arena, args.seed + 210, False, False, model),
        'selfplay_shield': evaluate_policy(policy, args.eval_episodes, arena, args.seed + 220, True, False, model),
    }
    if args.stress:
        tables['selfplay_raw_stress'] = evaluate_policy(policy, args.eval_episodes, arena, args.seed + 230, False, True, model)
        tables['selfplay_shield_stress'] = evaluate_policy(policy, args.eval_episodes, arena, args.seed + 240, True, True, model)
    summaries = {name: save_evaluation(df, out / 'reports', name) for name, df in tables.items()}
    make_dashboard(tables, out / 'reports' / 'selfplay_mujoco_validation_dashboard.png')
    print('[3/5] rendering self-play champion in headless vectorized viewer')
    final_elo = sp_result['manifest'].get('final_elo', [])
    opp_role = None
    for row in final_elo:
        if row.get('role') != sp_result['manifest'].get('best_role'):
            opp_role = row.get('role')
            break
    opp_policy = policy
    if opp_role:
        candidate = out / sp_result['manifest']['population_dir'] / f'{opp_role}.pt'
        if candidate.exists():
            opp_policy = load_selfplay_policy(candidate, device=args.device or 'cpu')
    render_metrics = render_selfplay_vectorized_gif(policy, opp_policy, out / 'videos' / 'ghostfighter3_selfplay_demo.gif', arena=arena, seed=args.seed + 999, steps=min(args.steps, 100), domain_randomization=not args.no_domain_randomization)
    (out / 'reports' / 'selfplay_demo_metrics.json').write_text(json.dumps(render_metrics, indent=2), encoding='utf-8')
    print('[4/5] writing Isaac Lab export package')
    isaac = write_isaac_lab_export(out / 'isaac_lab_export', model, DomainRandomizationConfig() if not args.no_domain_randomization else DomainRandomizationConfig(enabled=False).scaled(0.0), IsaacLabExportConfig(num_envs=max(args.num_envs, 4096)))
    print('[5/5] writing self-play run card')
    run_card = {
        'model_manifest': manifest,
        'selfplay': sp_result,
        'mujoco_validation': summaries,
        'render': render_metrics,
        'isaac_lab_export': isaac,
    }
    text = '# GhostFighter 3 Self-Play Reference Run\n\n'
    text += 'Population self-play, vectorized rollout training, domain randomization, and MuJoCo validation.\n\n'
    text += '```json\n' + json.dumps(run_card, indent=2) + '\n```\n\n'
    text += 'Boundary: this remains a simulation/research stack. Physical robot deployment still requires platform-specific certification, HIL validation, independent E-stop, current/thermal calibration, and supervised low-torque dry runs.\n'
    (out / 'SELFPLAY_RUN_CARD.md').write_text(text, encoding='utf-8')
    print(f'done: {out}')


def cmd_isaac_export(args) -> None:
    _set_torch_threads(args)
    out = Path(args.out)
    arena = _arena(args)
    model, _manifest = _ensure_model(out, arena)
    cfg = IsaacLabExportConfig(num_envs=args.isaac_num_envs, episode_length_s=args.isaac_episode_length_s, sim_dt=args.isaac_sim_dt, decimation=args.isaac_decimation)
    domain = DomainRandomizationConfig() if not args.no_domain_randomization else DomainRandomizationConfig(enabled=False).scaled(0.0)
    result = write_isaac_lab_export(out / 'isaac_lab_export', model, domain, cfg)
    print(json.dumps(result, indent=2))


def cmd_backend_smoke(args) -> None:
    _set_torch_threads(args)
    from .vectorized_backend import VectorizedG1CombatEnv
    domain = DomainRandomizationConfig() if not args.no_domain_randomization else DomainRandomizationConfig(enabled=False).scaled(0.0)
    env = VectorizedG1CombatEnv(args.num_envs, arena=_arena(args), device=args.device, seed=args.seed, domain_randomization=domain)
    metrics = env.rollout_random(args.horizon)
    metrics['isaac_lab_available'] = isaac_lab_available()
    print(json.dumps(metrics, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='ghostfighter3', description='Unitree G1 raw-torque humanoid combat pipeline')
    sub = p.add_subparsers(dest='cmd', required=True)

    def common(sp):
        sp.add_argument('--out', default='runs/gf3')
        sp.add_argument('--episodes', type=int, default=12)
        sp.add_argument('--steps', type=int, default=90)
        sp.add_argument('--eval-episodes', type=int, default=5)
        sp.add_argument('--epochs', type=int, default=3)
        sp.add_argument('--seed', type=int, default=7)
        sp.add_argument('--frame-skip', type=int, default=5)
        sp.add_argument('--half-extent', type=float, default=1.45)
        sp.add_argument('--hidden', type=int, default=192)
        sp.add_argument('--batch-size', type=int, default=256)
        sp.add_argument('--lr', type=float, default=3e-4)
        sp.add_argument('--stress', action='store_true')
        sp.add_argument('--torch-threads', type=int, default=1)
        return sp

    def selfplay_args(sp):
        common(sp)
        sp.add_argument('--generations', type=int, default=4)
        sp.add_argument('--num-envs', type=int, default=256)
        sp.add_argument('--horizon', type=int, default=96)
        sp.add_argument('--ppo-epochs', type=int, default=3)
        sp.add_argument('--minibatch-size', type=int, default=2048)
        sp.add_argument('--gamma', type=float, default=0.985)
        sp.add_argument('--gae-lambda', type=float, default=0.92)
        sp.add_argument('--clip-ratio', type=float, default=0.20)
        sp.add_argument('--entropy-coef', type=float, default=0.010)
        sp.add_argument('--value-coef', type=float, default=0.50)
        sp.add_argument('--selfplay-lr', type=float, default=2.5e-4)
        sp.add_argument('--selfplay-hidden', type=int, default=256)
        sp.add_argument('--target-steps', type=int, default=None, help='Minimum vectorized policy steps. Use 1000000+ for serious runs.')
        sp.add_argument('--eval-envs', type=int, default=96)
        sp.add_argument('--eval-steps', type=int, default=90)
        sp.add_argument('--device', default=None, help='cpu, cuda, cuda:0, etc.')
        sp.add_argument('--no-domain-randomization', action='store_true')
        sp.add_argument('--export-isaac-lab', action='store_true')
        return sp

    sp = common(sub.add_parser('all')); sp.set_defaults(func=cmd_all)
    sp = common(sub.add_parser('build-model')); sp.set_defaults(func=cmd_build_model)
    sp = common(sub.add_parser('dataset')); sp.set_defaults(func=cmd_dataset)
    sp = common(sub.add_parser('train')); sp.add_argument('--dataset', default=None); sp.set_defaults(func=cmd_train)
    sp = common(sub.add_parser('eval')); sp.add_argument('--policy', default='runs/gf3/models/bc_policy.pt'); sp.set_defaults(func=cmd_eval)
    sp = common(sub.add_parser('render')); sp.add_argument('--policy', default='runs/gf3/models/bc_policy.pt'); sp.add_argument('--safety', action='store_true'); sp.set_defaults(func=cmd_render)

    sp = selfplay_args(sub.add_parser('selfplay')); sp.set_defaults(func=cmd_selfplay)
    sp = selfplay_args(sub.add_parser('selfplay-all')); sp.set_defaults(func=cmd_selfplay_all)
    sp = selfplay_args(sub.add_parser('all-selfplay')); sp.set_defaults(func=cmd_selfplay_all)
    sp = common(sub.add_parser('eval-selfplay')); sp.add_argument('--policy', default='runs/gf3/models/selfplay_best.pt'); sp.add_argument('--device', default=None); sp.set_defaults(func=cmd_eval_selfplay)
    sp = common(sub.add_parser('render-selfplay')); sp.add_argument('--policy', default='runs/gf3/models/selfplay_best.pt'); sp.add_argument('--device', default=None); sp.add_argument('--safety', action='store_true'); sp.set_defaults(func=cmd_render_selfplay)
    sp = selfplay_args(sub.add_parser('backend-smoke')); sp.set_defaults(func=cmd_backend_smoke)
    sp = selfplay_args(sub.add_parser('benchmark-vectorized')); sp.set_defaults(func=cmd_backend_smoke)
    sp = selfplay_args(sub.add_parser('isaac-export'))
    sp.add_argument('--isaac-num-envs', type=int, default=4096)
    sp.add_argument('--isaac-episode-length-s', type=float, default=8.0)
    sp.add_argument('--isaac-sim-dt', type=float, default=0.005)
    sp.add_argument('--isaac-decimation', type=int, default=4)
    sp.set_defaults(func=cmd_isaac_export)
    sp = selfplay_args(sub.add_parser('export-isaac-lab'))
    sp.add_argument('--isaac-num-envs', type=int, default=4096)
    sp.add_argument('--isaac-episode-length-s', type=float, default=8.0)
    sp.add_argument('--isaac-sim-dt', type=float, default=0.005)
    sp.add_argument('--isaac-decimation', type=int, default=4)
    sp.set_defaults(func=cmd_isaac_export)
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
