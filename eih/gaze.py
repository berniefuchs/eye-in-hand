"""Gaze controller: keep the tag centred in the image while sweeping the camera across the line of sight.

Two tasks, strictly prioritized:

1. Gaze (2 DoF). The tag's normalized image offset e = ((u - cx)/fx, (v - cy)/fy)
   is a small-angle bearing error in the camera frame (x right, y down, z forward).
   For a point p in the camera frame and a camera angular velocity w, dp/dt = -w x p,
   so for the optical axis p = (0, 0, 1): dp_x/dt = -w_y and dp_y/dt = +w_x. The
   proportional law that drives e to zero is therefore

       w_cam = k_gaze * (-e_y, +e_x, 0)        (roll about the line of sight stays free).

2. Excitation (lateral motion). A sinusoidal camera velocity across the line of
   sight, v_cam = (A * 2*pi*f * cos(2*pi*f*t), 0, 0) in the camera frame, is the
   motion that creates parallax (see eih.estimators: the persistency-of-excitation
   condition). It is solved *inside* the null space of the gaze task (task-priority
   redundancy resolution, Siciliano & Slotine 1991), so it can never disturb the
   centring and is still achieved whenever the arm's redundancy allows:

       qdot_1 = J_g^+ w_des                                  (gaze, highest priority)
       N_1    = I - J_g^+ J_g                                 (its null-space projector)
       qdot   = qdot_1 + (J_v N_1)^+ (v_des - J_v qdot_1)     (translation within that null space)

   J_g (2 x 6) maps joint rates to the camera's angular velocity about its x and y
   axes, J_v (3 x 6) to the camera's linear velocity; both come from MuJoCo's body
   Jacobian at the camera point. Pseudo-inverses are damped (Levenberg style) so the
   law stays bounded near singular poses; the result is clamped to the joint-velocity
   limit and the supervisor's safety filter clamps again.

   Feedforward: translating by v_cam makes a target at range r drift in the image at
   -v_xy / r; with the range from the tag size the gaze command cancels that drift in
   advance, w_ff = (v_y / r, -v_x / r, 0), so feedback only handles the rest.

With the tag not visible the controller returns zero velocity; the supervisor's
watchdog then returns to hold if that persists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from eih.arm_safety import N_ARM, ForwardKinematics
from eih.camera import Intrinsics
from eih.frames import compose


@dataclass
class GazeGains:
    k_gaze: float = 2.0            # 1/s, proportional gain on the bearing error
    amplitude_m: float = 0.10      # excitation amplitude across the line of sight
    freq_hz: float = 0.25          # excitation frequency
    axis_cam: tuple[float, float, float] = (1.0, 0.0, 0.0)   # excitation direction in the camera frame
    damping: float = 0.05          # damped least squares lambda
    qdot_max: float = 0.8          # rad/s per joint
    lost_timeout_s: float = 0.5    # after this long without a detection, stop commanding


class CameraJacobian:
    """Linear and angular velocity of the camera frame w.r.t. joint rates (base frame)."""

    def __init__(self, fk: ForwardKinematics, body: str, t_body_cam: np.ndarray, R_body_cam: np.ndarray) -> None:
        self.fk = fk
        self.mj = fk._mj
        self.bid = fk.body_id(body)
        self.t_cam = np.asarray(t_body_cam, float)
        self.R_cam = np.asarray(R_body_cam, float)

    def pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pb, Rb = self.fk.body_pose(q, self.mj.mj_id2name(self.fk.model, self.mj.mjtObj.mjOBJ_BODY, self.bid))
        return compose(pb, Rb, self.t_cam, self.R_cam)

    def jacobians(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(J_v, J_w, cam_pos, cam_R): 3x6 linear and 3x6 angular Jacobians in the base frame."""
        m, d = self.fk.model, self.fk.data
        self.fk._set_q(q)                                    # mj_kinematics at q
        self.mj.mj_comPos(m, d)                              # subtree COMs, needed by mj_jac
        c, R = self.pose(q)
        jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
        self.mj.mj_jac(m, d, jacp, jacr, c, self.bid)
        return jacp[:, :N_ARM], jacr[:, :N_ARM], c, R


def damped_pinv(J: np.ndarray, lam: float) -> np.ndarray:
    """J^T (J J^T + lam^2 I)^-1: bounded near singularities."""
    JJt = J @ J.T
    return J.T @ np.linalg.inv(JJt + lam**2 * np.eye(JJt.shape[0]))


class GazeController:
    def __init__(self, jac: CameraJacobian, intr: Intrinsics, gains: GazeGains | None = None) -> None:
        self.jac = jac
        self.intr = intr
        self.g = gains or GazeGains()
        self.t_last_seen: float | None = None
        self.last = {}

    def pixel_error(self, pixel: np.ndarray) -> np.ndarray:
        return np.array([(pixel[0] - self.intr.cx) / self.intr.fx, (pixel[1] - self.intr.cy) / self.intr.fy])

    def step(self, q: np.ndarray, pixel: np.ndarray | None, t: float, range_m: float | None = None) -> np.ndarray:
        """Joint velocities (6,) for the current joints and the tag's pixel position (None = not seen)."""
        g = self.g
        if pixel is None:
            return np.zeros(N_ARM)                                   # hold still; the supervisor's watchdog takes over
        self.t_last_seen = t
        Jv, Jw, c, R = self.jac.jacobians(q)
        e = self.pixel_error(pixel)
        v_cam = np.asarray(g.axis_cam, float) * (g.amplitude_m * 2 * np.pi * g.freq_hz * np.cos(2 * np.pi * g.freq_hz * t))
        w_cam = g.k_gaze * np.array([-e[1], e[0], 0.0])              # gaze feedback (camera frame)
        if range_m is not None and range_m > 0.05:
            w_cam = w_cam + np.array([v_cam[1] / range_m, -v_cam[0] / range_m, 0.0])   # feedforward: cancel the parallax drift
        J_g = (R.T @ Jw)[:2]                                         # camera-frame x,y angular rates vs joints
        w_g = w_cam[:2]
        v_des = R @ v_cam                                            # excitation across the line of sight (base frame)
        Jg_pinv = damped_pinv(J_g, g.damping)
        qdot_1 = Jg_pinv @ w_g                                       # primary task: gaze
        N_1 = np.eye(N_ARM) - Jg_pinv @ J_g                           # null-space projector of the gaze task
        qdot = qdot_1 + damped_pinv(Jv @ N_1, g.damping) @ (v_des - Jv @ qdot_1)   # secondary task inside the null space
        scale = max(1.0, np.abs(qdot).max() / g.qdot_max)
        qdot = qdot / scale
        self.last = {"e": e, "w_cam": w_cam, "v_cam": v_cam, "scale": scale, "gaze_residual": float(np.linalg.norm(J_g @ qdot - w_g))}
        return qdot
