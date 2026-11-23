"""Target-position estimators for a moving camera: EKF baseline and a non-linearizing observer.

Problem
-------
A static target (the AprilTag centre) sits at an unknown position p in the base
frame. At time k the camera is at position c_k with rotation R_k (camera frame to
base frame), both known from the joint encoders and forward kinematics. The image
gives the tag's pixel position (u, v), and the tag's apparent size gives a noisy
range r. From the pixel we form the unit bearing in the camera frame,

    d_cam = normalize([(u - cx) / fx, (v - cy) / fy, 1]),        b = R_k d_cam,

so b is the unit line-of-sight direction in the base frame. The true target lies
on the ray  p = c_k + rho * b  for some rho > 0.

Observer (the course-relevant part)
-----------------------------------
Let P = I - b b^T be the projector onto the plane orthogonal to the bearing. The
truth satisfies P (p - c) = 0, and with the measured range also b^T (p - c) = r.
The observer moves the estimate towards the measured ray and, if a range is
available, towards the measured point on it:

    d/dt p_hat = - k_t P (p_hat - c) - k_r b b^T (p_hat - c - r b).

With the error e = p_hat - p and noise-free measurements, P (p - c) = 0 and
b^T (p - c) = r give the error dynamics

    d/dt e = - (k_t P + k_r b b^T) e  =  - K(t) e.

Take V = 1/2 |e|^2. Then  dV/dt = - e^T K(t) e = - k_t |P e|^2 - k_r (b^T e)^2 <= 0.
* With range (k_r > 0): K(t) has eigenvalues {k_t, k_t, k_r} for every bearing, so
  dV/dt <= - 2 min(k_t, k_r) V and the error converges exponentially from ANY
  initial estimate, moving camera or not.
* Bearing only (k_r = 0): dV/dt = - k_t |P(t) e|^2. The component of e along the
  bearing is invisible to a single measurement. Convergence requires the bearings
  to rotate so that  (1/T) integral_t^{t+T} P(tau) dtau >= alpha I  (persistency of
  excitation): the camera must move sideways relative to the line of sight. That is
  exactly what scripted and active camera motion provide and a static camera does not.
No Jacobian of the measurement model is evaluated at the estimate anywhere: the
measurement enters only through the projector P and the bearing b, which is why
the design is called non-linearizing and why the argument above holds globally.

Discrete form: between images b is held constant, so the ODE decouples along b and
across it and integrates exactly over dt (P and b b^T are complementary projectors):

    p_hat <- p_hat - (1 - exp(-k_t dt)) P (p_hat - c) - (1 - exp(-k_r dt)) b b^T (p_hat - c - r b).

Least-squares observer (adaptive gain, still non-linearizing)
---------------------------------------------------------------
The constant-gain observer above is the *gradient* estimator of adaptive control:
its error along the current line of sight shrinks only as fast as the bearing
rotates, because every update re-aligns the error with the ray. The
*least-squares* estimator keeps the same residuals but weights them by the
inverse of the accumulated information (Slotine & Li, Applied Nonlinear
Control, sec. 8.7, with bounded-gain forgetting):

    d/dt Omega = - lambda Omega + P + w_r b b^T,          Omega(0) = Omega_0 > 0,
    d/dt p_hat = - Omega^{-1} [ P (p_hat - c) + w_r b b^T (p_hat - c - r b) ].

Error dynamics (noise-free): d/dt e = - Omega^{-1} (P + w_r b b^T) e.
With V = e^T Omega e:  dV/dt = - lambda e^T Omega e - e^T (P + w_r b b^T) e <= 0,
so e stays bounded for any initial estimate, and it converges exponentially
under the same persistency-of-excitation condition as the gradient observer.
The difference is the gain: in a direction with little accumulated information
Omega is small and Omega^{-1} is large, so the first parallax that appears is
used at once instead of leaking in at the constant rate k_t. Bounded-gain
forgetting lambda = lambda_0 (1 - |Omega| / k_0) keeps Omega from blowing up
(so the estimator stays alert to a target that moves) and from collapsing
(so the gain never becomes infinite). Still no Jacobian at the estimate:
P and b come from the measurement alone.

EKF baseline
------------
State p, static process model with small process noise, measurement
h(p) = [fx X / Z + cx, fy Y / Z + cy, |p - c|] with [X, Y, Z] = R^T (p - c), and its
Jacobian evaluated at the current estimate (the linearization the observer avoids).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from eih.camera import Intrinsics


@dataclass(frozen=True)
class Measurement:
    """One tag observation together with the camera pose it was taken from."""

    t: float                      # time (s)
    cam_pos: np.ndarray           # (3,) camera position in the base frame
    cam_R: np.ndarray             # (3,3) rotation camera -> base
    pixel: np.ndarray             # (2,) tag centre (u, v)
    range_m: float | None         # tag range from its apparent size, or None (bearing only)

    def bearing_cam(self, intr: Intrinsics) -> np.ndarray:
        d = np.array([(self.pixel[0] - intr.cx) / intr.fx, (self.pixel[1] - intr.cy) / intr.fy, 1.0])
        return d / np.linalg.norm(d)

    def bearing_base(self, intr: Intrinsics) -> np.ndarray:
        return self.cam_R @ self.bearing_cam(intr)


class Estimator(Protocol):
    name: str
    p_hat: np.ndarray

    def update(self, m: Measurement) -> np.ndarray: ...


# ============================================================================ observer

@dataclass
class ObserverGains:
    k_t: float = 2.0      # 1/s, transverse (bearing) gain
    k_r: float = 1.0      # 1/s, along-the-ray (range) gain; 0 = bearing-only


class NonlinearObserver:
    """Line-of-sight projection observer; see the module docstring for the Lyapunov argument."""

    name = "observer"

    def __init__(self, p0: np.ndarray, intr: Intrinsics, gains: ObserverGains | None = None) -> None:
        self.p_hat = np.asarray(p0, float).copy()
        self.intr = intr
        self.g = gains or ObserverGains()
        self._t_last: float | None = None

    def update(self, m: Measurement) -> np.ndarray:
        dt = 0.0 if self._t_last is None else max(0.0, m.t - self._t_last)
        self._t_last = m.t
        if dt == 0.0:
            return self.p_hat
        b = m.bearing_base(self.intr)                 # unit line of sight in the base frame
        rel = self.p_hat - m.cam_pos                  # estimate relative to the camera
        P_rel = rel - b * (b @ rel)                   # P (p_hat - c): offset of the estimate from the measured ray
        self.p_hat = self.p_hat - (1.0 - np.exp(-self.g.k_t * dt)) * P_rel
        if m.range_m is not None and self.g.k_r > 0:
            along = b @ rel - m.range_m               # b^T (p_hat - c) - r: range error along the ray
            self.p_hat = self.p_hat - (1.0 - np.exp(-self.g.k_r * dt)) * along * b
        return self.p_hat


@dataclass
class LSGains:
    omega0: float = 0.05       # initial information (1/m^2); small = "no idea", so early measurements act fully
    range_weight: float = 0.3  # weight of the range residual relative to the bearing residuals
    lambda0: float = 0.1       # 1/s, forgetting rate at zero information
    k0: float = 400.0          # information bound (1/m^2) at which forgetting stops


class LeastSquaresObserver:
    """Least-squares (information-weighted) line-of-sight observer with bounded-gain forgetting."""

    name = "ls_observer"

    def __init__(self, p0: np.ndarray, intr: Intrinsics, gains: LSGains | None = None) -> None:
        self.p_hat = np.asarray(p0, float).copy()
        self.intr = intr
        self.g = gains or LSGains()
        self.Omega = np.eye(3) * self.g.omega0
        self._t_last: float | None = None

    def update(self, m: Measurement) -> np.ndarray:
        dt = 0.0 if self._t_last is None else max(0.0, m.t - self._t_last)
        self._t_last = m.t
        if dt == 0.0:
            return self.p_hat
        b = m.bearing_base(self.intr)
        Pb = np.eye(3) - np.outer(b, b)                         # projector orthogonal to the line of sight
        rel = self.p_hat - m.cam_pos
        W = Pb.copy()                                           # regressor: this measurement's information
        residual = Pb @ rel                                     # P (p_hat - c)
        if m.range_m is not None and self.g.range_weight > 0:
            W = W + self.g.range_weight * np.outer(b, b)
            residual = residual + self.g.range_weight * (b @ rel - m.range_m) * b
        lam = self.g.lambda0 * max(0.0, 1.0 - np.linalg.norm(self.Omega, 2) / self.g.k0)
        self.Omega = self.Omega * np.exp(-lam * dt) + W * dt    # bounded-gain forgetting + new information
        self.p_hat = self.p_hat - np.linalg.solve(self.Omega, residual) * dt
        return self.p_hat


# ============================================================================ EKF

@dataclass
class EKFNoise:
    sigma_px: float = 2.0         # pixel noise (std)
    sigma_range: float = 0.03     # range noise (std, m)
    q_process: float = 1e-6       # process noise per second (m^2/s), keeps P from collapsing


class EKF:
    """Extended Kalman filter on the target position with pixel + range measurements."""

    name = "ekf"

    def __init__(self, p0: np.ndarray, intr: Intrinsics, P0: np.ndarray | float = 0.25, noise: EKFNoise | None = None) -> None:
        self.p_hat = np.asarray(p0, float).copy()
        self.P = np.eye(3) * float(P0) if np.isscalar(P0) else np.asarray(P0, float).copy()
        self.intr = intr
        self.n = noise or EKFNoise()
        self._t_last: float | None = None

    def _h_and_H(self, p: np.ndarray, m: Measurement) -> tuple[np.ndarray, np.ndarray]:
        """Predicted measurement [u, v, range] and its Jacobian w.r.t. p (3x3)."""
        X, Y, Z = m.cam_R.T @ (p - m.cam_pos)          # target in the camera frame
        fx, fy = self.intr.fx, self.intr.fy
        rng = float(np.linalg.norm(p - m.cam_pos))
        h = np.array([fx * X / Z + self.intr.cx, fy * Y / Z + self.intr.cy, rng])
        # d(pixel)/d(camera coords), then chain through d(camera coords)/dp = R^T
        J_pix = np.array([[fx / Z, 0.0, -fx * X / Z**2], [0.0, fy / Z, -fy * Y / Z**2]])
        H = np.vstack([J_pix @ m.cam_R.T, ((p - m.cam_pos) / rng)[None, :]])
        return h, H

    def update(self, m: Measurement) -> np.ndarray:
        dt = 0.0 if self._t_last is None else max(0.0, m.t - self._t_last)
        self._t_last = m.t
        self.P = self.P + np.eye(3) * self.n.q_process * dt     # predict: static target
        h, H = self._h_and_H(self.p_hat, m)
        if m.range_m is None:
            z = np.asarray(m.pixel, float)
            h, H = h[:2], H[:2]
            Rn = np.eye(2) * self.n.sigma_px**2
        else:
            z = np.array([m.pixel[0], m.pixel[1], m.range_m])
            Rn = np.diag([self.n.sigma_px**2, self.n.sigma_px**2, self.n.sigma_range**2])
        S = H @ self.P @ H.T + Rn
        K = self.P @ H.T @ np.linalg.inv(S)
        self.p_hat = self.p_hat + K @ (z - h)
        self.P = (np.eye(3) - K @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        return self.p_hat

    def nees(self, p_true: np.ndarray) -> float:
        """Normalized estimation error squared; ~3 on average if the covariance is honest."""
        e = self.p_hat - np.asarray(p_true, float)
        return float(e @ np.linalg.solve(self.P, e))


# ============================================================================ synthetic measurements

def synthesize(p_true: np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray, t: float, intr: Intrinsics,
               sigma_px: float = 0.0, sigma_range: float = 0.0, with_range: bool = True,
               rng: np.random.Generator | None = None) -> Measurement | None:
    """Project the true target into the camera; None if it is behind the camera or off the image."""
    X, Y, Z = cam_R.T @ (np.asarray(p_true, float) - cam_pos)
    if Z <= 0.05:
        return None
    u, v = intr.fx * X / Z + intr.cx, intr.fy * Y / Z + intr.cy
    if not (0 <= u < intr.width and 0 <= v < intr.height):
        return None
    r = float(np.sqrt(X * X + Y * Y + Z * Z))
    if rng is not None:
        u += rng.normal(0, sigma_px)
        v += rng.normal(0, sigma_px)
        r += rng.normal(0, sigma_range)
    return Measurement(t=t, cam_pos=np.asarray(cam_pos, float), cam_R=np.asarray(cam_R, float),
                       pixel=np.array([u, v]), range_m=r if with_range else None)
