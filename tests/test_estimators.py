import numpy as np
import pytest

from eih.camera import Intrinsics
from eih.estimators import EKF, EKFNoise, LeastSquaresObserver, LSGains, Measurement, NonlinearObserver, ObserverGains, synthesize
from eih.frames import rpy_to_matrix

INTR = Intrinsics(fx=953.6, fy=953.6, cx=966.9, cy=598.9, width=1920, height=1200)
P_TRUE = np.array([0.45, 0.05, 0.20])
DT = 1 / 30


def look_at(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation camera->base with the optical axis (z) pointing at target, x right, y down."""
    z = target - cam_pos
    z = z / np.linalg.norm(z)
    up = np.array([0, 0, 1.0])
    x = np.cross(-up, z)                  # image x to the right when y points down
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def camera_path(kind: str, n: int, amp: float = 0.15):
    """Yield (t, cam_pos, cam_R) for a camera 0.5 m from the target, gazing at it."""
    base = P_TRUE + np.array([-0.5, 0.0, 0.05])
    for k in range(n):
        t = k * DT
        if kind == "static":
            c = base
        elif kind == "lateral":
            c = base + np.array([0.0, amp * np.sin(2 * np.pi * 0.25 * t), 0.0])
        elif kind == "radial":
            c = base + np.array([amp * np.sin(2 * np.pi * 0.25 * t), 0.0, 0.0])
        else:
            raise ValueError(kind)
        yield t, c, look_at(c, P_TRUE)


def run(est, kind, n, with_range, sigma_px=0.0, sigma_r=0.0, seed=0, amp=0.15):
    rng = np.random.default_rng(seed) if (sigma_px or sigma_r) else None
    errs = []
    for t, c, R in camera_path(kind, n, amp):
        m = synthesize(P_TRUE, c, R, t, INTR, sigma_px, sigma_r, with_range=with_range, rng=rng)
        assert m is not None
        est.update(m)
        errs.append(np.linalg.norm(est.p_hat - P_TRUE))
    return np.array(errs)


@pytest.mark.parametrize("make", [
    lambda p0: NonlinearObserver(p0, INTR),
    lambda p0: LeastSquaresObserver(p0, INTR),
    lambda p0: EKF(p0, INTR, P0=0.3),
])
def test_small_error_converges_with_range_even_static(make):
    errs = run(make(P_TRUE + np.array([0.05, -0.03, 0.04])), "static", 300, with_range=True)
    assert errs[-1] < 1e-3, errs[-1]


@pytest.mark.parametrize("make, tol", [
    (lambda p0: NonlinearObserver(p0, INTR), 1e-3),       # exponential: 0.02 mm at 10 s (measured 2026-11-23)
    (lambda p0: LeastSquaresObserver(p0, INTR), 1e-2),    # 1/t tail until forgetting: 4 mm at 10 s
])
def test_observers_converge_from_large_error_static_with_range(make, tol):
    errs = run(make(P_TRUE + np.array([0.4, 0.3, -0.2])), "static", 300, with_range=True)
    assert errs[-1] < tol, errs[-1]


def test_ekf_from_large_error_static_keeps_a_linearization_bias():
    # Measured 2026-11-23: the EKF linearized at a 0.54 m wrong estimate settles 2.5 cm off and,
    # with a static camera, gets no new information to correct it. The observers do not have this.
    errs = run(EKF(P_TRUE + np.array([0.4, 0.3, -0.2]), INTR, P0=0.3), "static", 300, with_range=True)
    assert 0.01 < errs[-1] < 0.05, errs[-1]


def test_observer_bearing_only_static_leaves_range_unobservable():
    p0 = P_TRUE + np.array([0.0, 0.1, 0.0])           # error perpendicular to the line of sight
    est = NonlinearObserver(p0, INTR, ObserverGains(k_t=2.0, k_r=0.0))
    errs = run(est, "static", 300, with_range=False)
    assert errs[-1] < 1e-3                              # transverse error is driven to zero
    p0 = P_TRUE + np.array([0.1, 0.0, 0.0])             # error along the line of sight (camera at -x)
    est = NonlinearObserver(p0, INTR, ObserverGains(k_t=2.0, k_r=0.0))
    errs = run(est, "static", 300, with_range=False)
    assert errs[-1] > 0.09                              # invisible to a static camera: no convergence


def test_gradient_observer_bearing_only_lateral_motion_converges_slowly():
    p0 = P_TRUE + np.array([0.12, 0.0, 0.0])            # the range error a static camera cannot fix
    est = NonlinearObserver(p0, INTR, ObserverGains(k_t=1.0, k_r=0.0))
    errs = run(est, "lateral", 1200, with_range=False, amp=0.3)   # +-31 deg of parallax, 40 s
    assert errs[-1] < 0.005                              # persistency of excitation from sideways motion
    assert errs[299] > 0.03                              # ... but a constant gain uses it slowly
    est = NonlinearObserver(p0.copy(), INTR, ObserverGains(k_t=1.0, k_r=0.0))
    errs_radial = run(est, "radial", 1200, with_range=False, amp=0.3)
    assert errs_radial[-1] > errs[-1] * 5                # moving along the line of sight barely helps


def test_ls_observer_bearing_only_lateral_motion_converges_fast():
    p0 = P_TRUE + np.array([0.12, 0.0, 0.0])
    est = LeastSquaresObserver(p0, INTR, LSGains(range_weight=0.0))
    errs = run(est, "lateral", 300, with_range=False, amp=0.15)   # the smaller +-17 deg baseline, 10 s
    # measured 2026-11-23 from a 0.12 m along-ray error: gradient 90 mm, least-squares 8 mm, EKF 0.0 mm at 10 s
    assert errs[-1] < 0.01, errs[-1]                     # information-weighted gain uses the first parallax at once
    assert errs[-1] < run(NonlinearObserver(p0, INTR, ObserverGains(1.0, 0.0)), "lateral", 300, False, amp=0.15)[-1] / 5


def test_lyapunov_function_decreases_monotonically():
    p0 = P_TRUE + np.array([0.3, -0.2, 0.1])
    est = NonlinearObserver(p0, INTR, ObserverGains(k_t=2.0, k_r=0.5))
    errs = run(est, "lateral", 300, with_range=True)
    V = 0.5 * errs**2
    assert np.all(np.diff(V) <= 1e-12)                   # dV/dt <= 0, no noise


def test_ekf_jacobian_matches_finite_differences():
    c = P_TRUE + np.array([-0.5, 0.1, 0.05])
    R = look_at(c, P_TRUE)
    m = Measurement(0.0, c, R, np.zeros(2), 0.5)
    ekf = EKF(P_TRUE + 0.02, INTR)
    h0, H = ekf._h_and_H(ekf.p_hat, m)
    eps = 1e-6
    Hn = np.zeros_like(H)
    for i in range(3):
        dp = np.zeros(3); dp[i] = eps
        Hn[:, i] = (ekf._h_and_H(ekf.p_hat + dp, m)[0] - h0) / eps
    assert np.allclose(H, Hn, rtol=1e-4, atol=1e-3)


def test_ekf_consistency_with_noise():
    noise = EKFNoise(sigma_px=2.0, sigma_range=0.03)
    nees = []
    for seed in range(20):
        ekf = EKF(P_TRUE + np.array([0.05, -0.05, 0.05]), INTR, P0=0.01, noise=noise)
        run(ekf, "lateral", 200, with_range=True, sigma_px=2.0, sigma_r=0.03, seed=seed)
        nees.append(ekf.nees(P_TRUE))
    assert 0.5 < np.mean(nees) < 6.0, np.mean(nees)     # ~3 if the covariance is honest


@pytest.mark.parametrize("make, tol", [
    (lambda p0: NonlinearObserver(p0, INTR, ObserverGains(k_t=3.0, k_r=1.0)), 1e-3),
    (lambda p0: LeastSquaresObserver(p0, INTR), 1e-2),
])
def test_observers_tolerate_a_one_metre_initial_error(make, tol):
    e = run(make(P_TRUE + np.array([0.8, 0.6, -0.4])), "lateral", 300, with_range=True)
    assert e[-1] < tol, e[-1]


def test_ls_lyapunov_function_decreases():
    est = LeastSquaresObserver(P_TRUE + np.array([0.3, -0.2, 0.1]), INTR, LSGains(lambda0=0.0))
    V = []
    for t, c, R in camera_path("lateral", 300):
        est.update(synthesize(P_TRUE, c, R, t, INTR, with_range=True))
        e = est.p_hat - P_TRUE
        V.append(e @ est.Omega @ e)
    assert np.all(np.diff(V) <= 1e-9)                    # V = e^T Omega e is non-increasing without noise
