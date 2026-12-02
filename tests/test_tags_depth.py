from __future__ import annotations

import numpy as np

from eih.tags import depth_at_tag


def test_depth_at_tag_median_inside_quad() -> None:
    depth = np.full((100, 100), np.nan, np.float32)
    depth[30:70, 30:70] = 0.5
    depth[20:80, 20:80][np.isnan(depth[20:80, 20:80])] = 2.0   # border band farther away (smeared edges)
    corners = np.array([[20, 20], [80, 20], [80, 80], [20, 80]], float)
    assert abs(depth_at_tag(depth, corners, shrink=0.5) - 0.5) < 1e-6      # inner 50 %: 35..65 -> mostly 0.5
    assert depth_at_tag(None, corners) is None
    assert depth_at_tag(np.full((100, 100), np.nan, np.float32), corners) is None


def test_quad_centre_is_projective_centre() -> None:
    from eih.tags import quad_centre
    K = np.array([[950.0, 0, 960], [0, 950.0, 600], [0, 0, 1]])
    t = np.radians(30); R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    s, rho = 0.16, 0.45
    pts = [np.array([0, 0, rho]) + R @ np.array([x, y, 0]) for x, y in ((-s/2, s/2), (s/2, s/2), (s/2, -s/2), (-s/2, -s/2))]
    proj = lambda P: (K @ P)[:2] / (K @ P)[2]
    corners = np.array([proj(P) for P in pts])
    assert np.linalg.norm(quad_centre(corners) - proj(np.array([0, 0, rho]))) < 1e-6
    assert np.linalg.norm(corners.mean(axis=0) - proj(np.array([0, 0, rho]))) > 5    # the centroid is biased by > 5 px here
