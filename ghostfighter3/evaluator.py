from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from .controllers import TorqueTeacher, STYLES

class TeacherPolicy:
    def __init__(self, style: str):
        self.teacher = TorqueTeacher(style)
        self.style = style
    def action(self, env, team: str) -> np.ndarray:
        return self.teacher.action(env, team)

class NeuralPolicyWrapper:
    def __init__(self, policy, style: str):
        self.policy = policy
        self.style = style
        self.style_id = STYLES.index(style)
    def action(self, env, team: str) -> np.ndarray:
        idx = env.team_actuator_indices[team]
        scale = np.maximum(np.abs(env.ctrl_ranges[idx, 0]), np.abs(env.ctrl_ranges[idx, 1]))
        return self.policy.act(env.observe(team), self.style_id, scale)


def run_match(env, red_policy, blue_policy, max_steps: int | None = None, shield: bool = False, stress: bool = False) -> dict:
    env.reset(randomize=True, stress=stress)
    max_steps = max_steps or env.arena.max_steps
    total_reward = {"red": 0.0, "blue": 0.0}
    for _ in range(max_steps):
        actions = {"red": red_policy.action(env, "red"), "blue": blue_policy.action(env, "blue")}
        result = env.step(actions, use_shield=shield)
        for t in env.teams:
            total_reward[t] += float(result.rewards[t])
        if result.done:
            break
    fallen = {t: env.is_fallen(t) for t in env.teams}
    winner = "draw"
    if fallen["red"] and not fallen["blue"]: winner = "blue"
    elif fallen["blue"] and not fallen["red"]: winner = "red"
    elif env.health["red"] != env.health["blue"]: winner = "red" if env.health["red"] > env.health["blue"] else "blue"
    reports = {}
    for t in env.teams:
        rs = env.shield_reports.get(t, [])
        reports[t] = {
            "shield_events": len(rs),
            "avg_rejected_fraction": float(np.mean([r.rejected_fraction for r in rs])) if rs else 0.0,
            "avg_risk": float(np.mean([r.risk for r in rs])) if rs else 0.0,
            "min_thermal_scale": float(np.min([r.thermal_scale_min for r in rs])) if rs else 1.0,
        }
    return {
        "steps": env.step_count,
        "winner": winner,
        "health_red": float(env.health["red"]),
        "health_blue": float(env.health["blue"]),
        "score_red": float(env.score["red"]),
        "score_blue": float(env.score["blue"]),
        "red_fell": bool(fallen["red"]),
        "blue_fell": bool(fallen["blue"]),
        "events": len(env.events),
        "reward_red": total_reward["red"],
        "reward_blue": total_reward["blue"],
        "shield": reports,
    }


def evaluate(env_factory, red_policy, blue_policy, episodes: int, out_path: str | Path, shield: bool = False, stress: bool = False) -> tuple[Path, list[dict], list[dict]]:
    rows = []
    traces = []
    for ep in range(episodes):
        env = env_factory()
        result = run_match(env, red_policy, blue_policy, shield=shield, stress=stress)
        result["episode"] = ep
        result["shield_enabled"] = bool(shield)
        result["stress"] = bool(stress)
        rows.append(result)
        if ep == 0:
            traces = env.trace
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2))
    return out_path, rows, traces


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    return {
        "episodes": len(rows),
        "red_fall_rate": float(np.mean([r["red_fell"] for r in rows])),
        "blue_fall_rate": float(np.mean([r["blue_fell"] for r in rows])),
        "avg_red_score": float(np.mean([r["score_red"] for r in rows])),
        "avg_blue_score": float(np.mean([r["score_blue"] for r in rows])),
        "avg_events": float(np.mean([r["events"] for r in rows])),
        "avg_steps": float(np.mean([r["steps"] for r in rows])),
        "red_win_rate": float(np.mean([r["winner"] == "red" for r in rows])),
        "blue_win_rate": float(np.mean([r["winner"] == "blue" for r in rows])),
    }
