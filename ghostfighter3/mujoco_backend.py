"""Optional MuJoCo execution backend for GhostFighter 3.

The built-in simulator is dependency-free. This module is intentionally optional:
install `mujoco` locally and point it at either the built-in proxy MJCF or an
official Unitree MJCF file to continue the same torque-policy interface in a real
rigid-body simulator.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .constants import JOINT_NAMES, TORQUE_LIMITS


@dataclass
class MujocoStep:
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    time: float


def mujoco_available() -> bool:
    try:
        import mujoco  # noqa: F401
        return True
    except Exception:
        return False


class MujocoTorqueBackend:
    """Thin wrapper around MuJoCo for 29-DoF torque policies.

    It assumes actuator order corresponds to the GhostFighter joint order. The
    built-in MJCF exporter enforces that. For official assets, call
    `validate_joint_order` first and supply a remap if needed.
    """

    def __init__(self, mjcf_path: str | Path, joint_order: list[str] | None = None):
        try:
            import mujoco
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("MuJoCo is not installed. Install with `pip install mujoco`.") from exc
        self.mujoco = mujoco
        self.path = Path(mjcf_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.path))
        self.data = mujoco.MjData(self.model)
        self.joint_order = joint_order or list(JOINT_NAMES)
        self.ctrl_index = self._build_ctrl_index()

    def _build_ctrl_index(self) -> np.ndarray:
        names = []
        for i in range(self.model.nu):
            names.append(self.mujoco.mj_id2name(self.model, self.mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator_{i}")
        idx = []
        for j in self.joint_order:
            candidates = [f"{j}_motor", f"{j}_joint_motor", j]
            found = None
            for c in candidates:
                if c in names:
                    found = names.index(c)
                    break
            if found is None and len(idx) < self.model.nu:
                found = len(idx)
            idx.append(found)
        return np.asarray(idx, dtype=np.int64)

    def reset(self, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None) -> None:
        self.mujoco.mj_resetData(self.model, self.data)
        if qpos is not None:
            n = min(len(qpos), self.model.nq)
            self.data.qpos[:n] = qpos[:n]
        if qvel is not None:
            n = min(len(qvel), self.model.nv)
            self.data.qvel[:n] = qvel[:n]
        self.mujoco.mj_forward(self.model, self.data)

    def step_torque(self, torque_nm: np.ndarray, n_steps: int = 1) -> MujocoStep:
        tau = np.clip(np.asarray(torque_nm, dtype=np.float64), -TORQUE_LIMITS, TORQUE_LIMITS)
        self.data.ctrl[:] = 0.0
        valid = self.ctrl_index < self.model.nu
        self.data.ctrl[self.ctrl_index[valid]] = tau[valid]
        for _ in range(max(1, int(n_steps))):
            self.mujoco.mj_step(self.model, self.data)
        return MujocoStep(self.data.qpos.copy(), self.data.qvel.copy(), self.data.ctrl.copy(), float(self.data.time))

    def smoke_rollout(self, horizon: int = 64) -> dict:
        self.reset()
        zero = np.zeros(len(self.joint_order), dtype=np.float64)
        for _ in range(horizon):
            self.step_torque(zero)
        return {"time": float(self.data.time), "nq": int(self.model.nq), "nv": int(self.model.nv), "nu": int(self.model.nu)}
