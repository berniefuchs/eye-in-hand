"""Safety filter between every arm mode and i2rt.

Every joint target passes through ``SafetyFilter.apply`` before it reaches the
robot. The filter clamps to joint limits (model range minus a margin), limits
the change per tick and the joint velocity, and rejects targets whose
end-effector site leaves a workspace box (checked with MuJoCo forward
kinematics on the same model i2rt uses). It never commands anything itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

N_ARM = 6  # YAM arm joints; index 6 is the gripper


@dataclass(frozen=True)
class SafetyLimits:
    joint_lo: np.ndarray            # (6,) rad, margin already applied
    joint_hi: np.ndarray            # (6,)
    max_step: float                 # rad per tick
    max_vel: float                  # rad/s
    box_lo: np.ndarray              # (3,) m
    box_hi: np.ndarray              # (3,)

    @classmethod
    def from_config(cls, safety_cfg: dict[str, Any], model_lo: np.ndarray, model_hi: np.ndarray) -> "SafetyLimits":
        m = float(safety_cfg.get("joint_limit_margin_rad", 0.05))
        box = safety_cfg.get("workspace_box_m", {})
        lo = np.array([box.get("x", [-1, 1])[0], box.get("y", [-1, 1])[0], box.get("z", [-1, 1])[0]], float)
        hi = np.array([box.get("x", [-1, 1])[1], box.get("y", [-1, 1])[1], box.get("z", [-1, 1])[1]], float)
        return cls(
            joint_lo=np.asarray(model_lo, float)[:N_ARM] + m,
            joint_hi=np.asarray(model_hi, float)[:N_ARM] - m,
            max_step=float(safety_cfg.get("max_step_rad", 0.02)),
            max_vel=float(safety_cfg.get("max_joint_vel_rad_s", 1.0)),
            box_lo=lo,
            box_hi=hi,
        )


@dataclass
class SafetyResult:
    q_safe: np.ndarray
    clamped_joint_limit: bool = False
    clamped_step: bool = False
    clamped_vel: bool = False
    box_violation: bool = False
    ee_pos: np.ndarray | None = None
    events: list[str] = field(default_factory=list)

    @property
    def intervened(self) -> bool:
        return self.clamped_joint_limit or self.clamped_step or self.clamped_vel or self.box_violation


class ForwardKinematics:
    """MuJoCo forward kinematics of i2rt's YAM model for one site."""

    def __init__(self, xml_path: str, site: str = "grasp_site") -> None:
        import mujoco

        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site)
        if self.site_id < 0:
            names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(self.model.nsite)]
            raise ValueError(f"site {site!r} not in model; available: {names}")
        self.joint_lo = self.model.jnt_range[:N_ARM, 0].copy()
        self.joint_hi = self.model.jnt_range[:N_ARM, 1].copy()

    def _set_q(self, q: np.ndarray) -> None:
        n = min(N_ARM, self.model.nq)
        self.data.qpos[:] = 0.0
        self.data.qpos[:n] = np.asarray(q, float)[:n]
        self._mj.mj_kinematics(self.model, self.data)

    def site_pos(self, q: np.ndarray) -> np.ndarray:
        """Position (m) of the site in the model's base/world frame for arm joints q[:6]."""
        self._set_q(q)
        return self.data.site_xpos[self.site_id].copy()

    def body_id(self, name: str) -> int:
        bid = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise ValueError(f"body {name!r} not in model")
        return bid

    def body_pose(self, q: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(position (3,), rotation (3,3)) of a body frame in the base/world frame."""
        self._set_q(q)
        bid = self.body_id(name)
        return self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy()

    def all_body_poses(self, q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Poses of every named body (except world) for the rerun twin."""
        self._set_q(q)
        out = {}
        for bid in range(1, self.model.nbody):
            name = self._mj.mj_id2name(self.model, self._mj.mjtObj.mjOBJ_BODY, bid)
            out[name] = (self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy())
        return out


class SafetyFilter:
    def __init__(self, limits: SafetyLimits, fk: ForwardKinematics | None) -> None:
        self.limits = limits
        self.fk = fk
        self.allowed_lo = limits.joint_lo.copy()
        self.allowed_hi = limits.joint_hi.copy()

    def allow_pose(self, q: np.ndarray) -> None:
        """Widen the joint band to include q (e.g. the start/park pose, which sits on the
        model's range for the parked YAM); the margin must not stop the arm from returning there."""
        q = np.asarray(q, float)[:N_ARM]
        self.allowed_lo = np.minimum(self.allowed_lo, q)
        self.allowed_hi = np.maximum(self.allowed_hi, q)

    def apply(self, q_now: np.ndarray, q_target: np.ndarray, dt: float) -> SafetyResult:
        """Return the target to send. The gripper (index 6+) passes through unchanged."""
        L = self.limits
        q_now = np.asarray(q_now, float)
        q_t = np.asarray(q_target, float).copy()
        res = SafetyResult(q_safe=q_t)
        arm = slice(0, N_ARM)

        # Joint limits: never pull a joint that already sits outside the margin band
        # (e.g. the parked YAM at joint2 = joint3 = 0, the model's lower range), only
        # block motion further outward. So lo/hi widen to include the current position.
        lo = np.minimum(self.allowed_lo, q_now[arm])
        hi = np.maximum(self.allowed_hi, q_now[arm])
        lim = np.clip(q_t[arm], lo, hi)
        if np.any(lim != q_t[arm]):
            res.clamped_joint_limit = True
            res.events.append("joint_limit")
        q_t[arm] = lim

        step = q_t[arm] - q_now[arm]
        max_step = min(L.max_step, L.max_vel * dt) if dt > 0 else L.max_step
        over = np.abs(step) > max_step + 1e-12
        if np.any(over):
            if np.any(np.abs(step) > L.max_step + 1e-12):
                res.clamped_step = True
                res.events.append("max_step")
            if dt > 0 and np.any(np.abs(step) / dt > L.max_vel + 1e-9):
                res.clamped_vel = True
                res.events.append("max_vel")
            q_t[arm] = q_now[arm] + np.clip(step, -max_step, max_step)

        if self.fk is not None:
            p = self.fk.site_pos(q_t)
            res.ee_pos = p
            if np.any(p < L.box_lo) or np.any(p > L.box_hi):
                res.box_violation = True
                res.events.append("workspace_box")
                q_t[arm] = q_now[arm]  # refuse the move; hold where we are
        res.q_safe = q_t
        return res
