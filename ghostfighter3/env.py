"""MuJoCo Unitree-G1 duel environment for raw torque policies."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
import mujoco

from .config import ArenaConfig, PROJECT_ROOT, SOURCE_G1_XML
from .mjcf_builder import build_g1_duel_mjcf
from .constants import JOINT_NAMES, N_JOINTS, JOINT_LIMITS, TORQUE_LIMITS, NOMINAL_Q
from .controllers import TorqueTeacher


@dataclass
class StepResult:
    obs: np.ndarray
    reward: float
    done: bool
    info: dict


def _mjid(model: mujoco.MjModel, obj, name: str) -> int:
    idx = mujoco.mj_name2id(model, obj, name)
    if idx < 0:
        raise KeyError(f"MuJoCo object not found: {name}")
    return idx


class G1CombatEnv:
    """Two real-structure Unitree G1 29-DoF humanoids in a combat arena.

    The model is generated from the bundled Unitree G1 MJCF.  The environment
    exposes raw motor torques for one 29-DoF robot while a scripted torque teacher
    can drive the opponent.  It is deliberately small enough for CI and portfolio
    runs, but it uses MuJoCo rigid-body integration, free-floating bases, official
    joint names, joint ranges, inertias, and actuator force ranges.
    """

    def __init__(self, arena: ArenaConfig | None = None, model_path: str | Path | None = None, seed: int = 0, opponent_style: str = "counter"):
        self.arena = arena or ArenaConfig()
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.opponent = TorqueTeacher(opponent_style, seed=seed + 101)
        if model_path is None:
            model_path = PROJECT_ROOT / "reference_run" / "generated" / "g1_duel_primitive.xml"
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            build_g1_duel_mjcf(SOURCE_G1_XML, self.model_path, self.arena)
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep * self.arena.frame_skip)
        self.actuator_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator_{i}" for i in range(self.model.nu)]
        self.ctrl_ranges = self.model.actuator_ctrlrange.copy().astype(np.float32)
        self.team_actuator_indices = {
            "red": np.asarray([i for i, n in enumerate(self.actuator_names) if n.startswith("red_")], dtype=np.int64),
            "blue": np.asarray([i for i, n in enumerate(self.actuator_names) if n.startswith("blue_")], dtype=np.int64),
        }
        self.joint_ids: dict[str, list[int]] = {}
        self.qpos_adr: dict[str, np.ndarray] = {}
        self.qvel_adr: dict[str, np.ndarray] = {}
        self.root_qpos_adr: dict[str, int] = {}
        self.root_qvel_adr: dict[str, int] = {}
        self.body_ids: dict[str, int] = {}
        self.site_ids: dict[str, dict[str, int]] = {}
        self.joint_ranges: dict[str, np.ndarray] = {}
        for team in ("red", "blue"):
            jids = [_mjid(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{team}_{j}") for j in JOINT_NAMES]
            self.joint_ids[team] = jids
            self.qpos_adr[team] = np.asarray([self.model.jnt_qposadr[j] for j in jids], dtype=np.int64)
            self.qvel_adr[team] = np.asarray([self.model.jnt_dofadr[j] for j in jids], dtype=np.int64)
            root_j = _mjid(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{team}_floating_base_joint")
            self.root_qpos_adr[team] = int(self.model.jnt_qposadr[root_j])
            self.root_qvel_adr[team] = int(self.model.jnt_dofadr[root_j])
            self.body_ids[team] = _mjid(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{team}_pelvis")
            self.site_ids[team] = {
                "left_fist": _mjid(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{team}_left_fist"),
                "right_fist": _mjid(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{team}_right_fist"),
                "torso": _mjid(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{team}_torso_center"),
                "head": _mjid(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{team}_head_target"),
            }
            self.joint_ranges[team] = JOINT_LIMITS.copy()
        self.action_dim = N_JOINTS
        self.observation_dim = 4 * N_JOINTS + 3 + 4 + 6 + 3 + 3 + 2 + 2 + 2
        self.phase = 0.0
        self.step_count = 0
        self.health = {"red": 100.0, "blue": 100.0}
        self.hits = {"red": 0, "blue": 0}
        self.cooldown = {"red_left_fist": 0, "red_right_fist": 0, "blue_left_fist": 0, "blue_right_fist": 0}
        self.prev_sites: dict[str, np.ndarray] = {}
        self.reset()

    def reset(self, distance: float | None = None, red_style: str = "pressure", blue_style: str = "counter", damage: float = 0.0) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        d = float(distance if distance is not None else abs(self.arena.blue_spawn[0] - self.arena.red_spawn[0]))
        spawns = {
            "red": np.array([-d / 2, -0.16, self.arena.red_spawn[2]], dtype=np.float64),
            "blue": np.array([d / 2, 0.16, self.arena.blue_spawn[2]], dtype=np.float64),
        }
        quats = {"red": np.array([1.0, 0.0, 0.0, 0.0]), "blue": np.array([0.0, 0.0, 0.0, 1.0])}
        for team in ("red", "blue"):
            a = self.root_qpos_adr[team]
            self.data.qpos[a:a+3] = spawns[team]
            self.data.qpos[a+3:a+7] = quats[team]
            self.data.qpos[self.qpos_adr[team]] = NOMINAL_Q
            self.data.qvel[self.root_qvel_adr[team]: self.root_qvel_adr[team]+6] = 0.0
            self.data.qvel[self.qvel_adr[team]] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.phase = 0.0
        self.step_count = 0
        self.health = {"red": float(100.0 * (1.0 - damage)), "blue": 100.0}
        self.hits = {"red": 0, "blue": 0}
        self.cooldown = {k: 0 for k in self.cooldown}
        self.red_style = red_style
        self.blue_style = blue_style
        self.opponent = TorqueTeacher(blue_style, seed=self.seed + 101)
        self.prev_sites = self._site_snapshot()
        return self.observation("red")

    def _site_snapshot(self) -> dict[str, np.ndarray]:
        out = {}
        for team in ("red", "blue"):
            for name, sid in self.site_ids[team].items():
                out[f"{team}_{name}"] = self.data.site_xpos[sid].copy()
        return out

    def get_team_q(self, team: str) -> np.ndarray:
        return self.data.qpos[self.qpos_adr[team]].astype(np.float32).copy()

    def get_team_qvel(self, team: str) -> np.ndarray:
        return self.data.qvel[self.qvel_adr[team]].astype(np.float32).copy()

    def root_state(self, team: str) -> np.ndarray:
        qa = self.root_qpos_adr[team]
        va = self.root_qvel_adr[team]
        return np.concatenate([self.data.qpos[qa:qa+7], self.data.qvel[va:va+6]]).astype(np.float32)

    def root_pos(self, team: str) -> np.ndarray:
        return self.root_state(team)[:3]

    def relative_root(self, team: str) -> np.ndarray:
        other = "blue" if team == "red" else "red"
        return (self.root_state(other)[:3] - self.root_state(team)[:3]).astype(np.float32)

    def clip_team_action(self, team: str, tau: np.ndarray) -> np.ndarray:
        idx = self.team_actuator_indices[team]
        ranges = self.ctrl_ranges[idx]
        return np.clip(np.asarray(tau, dtype=np.float32), ranges[:, 0], ranges[:, 1]).astype(np.float32)

    def _set_ctrl(self, team: str, tau: np.ndarray) -> None:
        idx = self.team_actuator_indices[team]
        self.data.ctrl[idx] = self.clip_team_action(team, tau)


    def torso_up_z(self, team: str) -> float:
        bid = self.body_ids[team]
        z_axis = self.data.xmat[bid].reshape(3, 3)[:, 2]
        return float(z_axis[2])

    def _fallen(self, team: str) -> bool:
        root = self.root_state(team)
        z = float(root[2])
        upright = self.torso_up_z(team)
        return bool(z < 0.50 or upright < 0.46)

    def _score_hits(self) -> dict[str, float]:
        before = dict(self.health)
        cur = self._site_snapshot()
        for team, other in (("red", "blue"), ("blue", "red")):
            for fist in ("left_fist", "right_fist"):
                key = f"{team}_{fist}"
                self.cooldown[key] = max(0, self.cooldown[key] - 1)
                if self.cooldown[key] > 0:
                    continue
                pos = cur[key]
                prev = self.prev_sites.get(key, pos)
                speed = float(np.linalg.norm(pos - prev) / max(1e-6, self.dt))
                torso = cur[f"{other}_torso"]
                head = cur[f"{other}_head"]
                dist = min(float(np.linalg.norm(pos - torso)), float(np.linalg.norm(pos - head)))
                reach = 0.78
                if dist < reach and speed > 0.05:
                    dmg = min(4.5, 0.25 + 0.22 * speed + 2.0 * (reach - dist)) * (1.15 if "right" in fist else 1.0)
                    self.health[other] = max(0.0, self.health[other] - dmg)
                    self.hits[team] += 1
                    self.cooldown[key] = 12
        self.prev_sites = cur
        return {"red_damage": before["red"] - self.health["red"], "blue_damage": before["blue"] - self.health["blue"]}

    def observation(self, team: str = "red") -> np.ndarray:
        other = "blue" if team == "red" else "red"
        q = self.get_team_q(team)
        qv = self.get_team_qvel(team)
        oq = self.get_team_q(other)
        oqv = self.get_team_qvel(other)
        mid = (JOINT_LIMITS[:, 0] + JOINT_LIMITS[:, 1]) * 0.5
        half = np.maximum(1e-4, (JOINT_LIMITS[:, 1] - JOINT_LIMITS[:, 0]) * 0.5)
        root = self.root_state(team)
        oroot = self.root_state(other)
        rel = oroot[:3] - root[:3]
        relv = oroot[7:10] - root[7:10]
        ring = np.asarray([self.arena.half_extent - abs(root[0]), self.arena.half_extent - abs(root[1])], dtype=np.float32)
        obs = np.concatenate([
            np.clip((q - mid) / half, -1.5, 1.5),
            np.tanh(qv / 8.0),
            np.clip((oq - mid) / half, -1.5, 1.5),
            np.tanh(oqv / 8.0),
            root[:3], root[3:7], np.tanh(root[7:13] / 4.0),
            rel, np.tanh(relv / 4.0),
            np.asarray([self.health[team] / 100.0, self.health[other] / 100.0], dtype=np.float32),
            np.asarray([math.sin(self.phase), math.cos(self.phase)], dtype=np.float32),
            ring,
        ]).astype(np.float32)
        return obs

    def step(self, red_tau: np.ndarray, blue_tau: np.ndarray | None = None) -> StepResult:
        if blue_tau is None:
            blue_tau = self.opponent.action(self, "blue", self.phase + math.pi)
        red_tau = self.clip_team_action("red", red_tau)
        blue_tau = self.clip_team_action("blue", blue_tau)
        for _ in range(self.arena.frame_skip):
            self._set_ctrl("red", red_tau)
            self._set_ctrl("blue", blue_tau)
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        self.phase += 0.14
        damage = self._score_hits()
        red_fell = self._fallen("red")
        blue_fell = self._fallen("blue")
        done = bool(self.step_count >= self.arena.max_steps or red_fell or blue_fell or min(self.health.values()) <= 0.0)
        red_pos = self.root_pos("red")
        blue_pos = self.root_pos("blue")
        out_of_ring = abs(red_pos[0]) > self.arena.half_extent or abs(red_pos[1]) > self.arena.half_extent
        if out_of_ring:
            done = True
            red_fell = True
        reward = 0.06 * damage["blue_damage"] - 0.08 * damage["red_damage"]
        reward += 0.004 * (self.health["red"] - self.health["blue"])
        reward -= 1.5 if red_fell else 0.0
        reward += 1.2 if blue_fell else 0.0
        reward += 0.015
        info = {
            "red_health": float(self.health["red"]), "blue_health": float(self.health["blue"]),
            "red_fell": bool(red_fell), "blue_fell": bool(blue_fell),
            "red_hits": int(self.hits["red"]), "blue_hits": int(self.hits["blue"]),
            "red_damage": float(damage["red_damage"]), "blue_damage": float(damage["blue_damage"]),
            "step": int(self.step_count),
        }
        return StepResult(self.observation("red"), float(reward), done, info)
