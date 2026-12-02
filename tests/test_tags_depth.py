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
