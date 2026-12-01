import numpy as np

from eih.frames import rpy_to_matrix
from eih.hand_eye import _T, _inv, solve_hand_eye


def test_recovers_known_transform_with_noise():
    rng = np.random.default_rng(3)
    R_x = rpy_to_matrix(0.1, -0.2, 1.3); t_x = np.array([0.02, -0.03, 0.06])      # flange <- camera (truth)
    X = _T(R_x, t_x)
    tag_base = _T(rpy_to_matrix(0.0, 0.0, 0.4), np.array([0.9, 0.1, 0.05]))     # base <- tag
    flange, tag = [], []
    for k in range(18):
        Rf = rpy_to_matrix(*rng.uniform(-0.6, 0.6, 3)); tf = np.array([0.5, 0.0, 0.3]) + rng.uniform(-0.15, 0.15, 3)
        F = _T(Rf, tf)
        B = _inv(F @ X) @ tag_base                                                # camera <- tag
        # measurement noise: 2 mm, 0.3 deg
        Bn = B.copy(); Bn[:3, 3] += rng.normal(0, 0.002, 3)
        Bn[:3, :3] = rpy_to_matrix(*rng.normal(0, np.radians(0.3), 3)) @ Bn[:3, :3]
        flange.append(F); tag.append(Bn)
    res = solve_hand_eye(flange, tag)
    assert np.linalg.norm(res.t - t_x) < 0.004, res.t
    assert np.degrees(np.linalg.norm(np.array(res.rpy) - [0.1, -0.2, 1.3])) < 0.6, res.rpy
    assert np.median(res.residual_mm) < 6
    assert np.allclose(rpy_to_matrix(*res.rpy), res.R, atol=1e-6)


def test_rejects_pure_translations():
    import pytest
    F = [_T(np.eye(3), [0.1 * k, 0, 0.3]) for k in range(5)]
    B = [_T(np.eye(3), [0, 0, 0.5 - 0.1 * k]) for k in range(5)]
    with pytest.raises(ValueError):
        solve_hand_eye(F, B)
