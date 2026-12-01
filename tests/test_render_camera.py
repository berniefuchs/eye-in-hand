import os
import sys

import numpy as np
import pytest

pytest.importorskip("mujoco")
sys.path.insert(0, "scripts")
from arm_supervisor import build_sim_robot  # noqa: E402
from eih.camera import Intrinsics  # noqa: E402
from eih.config import load_config  # noqa: E402
from eih.render_camera import RenderedCamera  # noqa: E402
from eih.sim_camera import SyntheticCamera, Tag  # noqa: E402

INTR = Intrinsics(fx=953.6, fy=953.6, cx=966.9, cy=598.9, width=1920, height=1200)


def facing(cam_pos, tag_pos):
    """Tag rotation with its normal (+z) towards the camera; identity for a flat tag seen from above."""
    z = cam_pos - tag_pos; z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    if np.linalg.norm(x) < 1e-6:
        return np.eye(3)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def test_rendered_tag_detected_at_known_distance():
    r = build_sim_robot(load_config()["arm"], None)
    try:
        tag_pos = np.array([0.9, 0.0, 0.0]); cam_pos = np.array([0.9, 0.0, 0.5])
        tag = Tag(7, tag_pos, facing(cam_pos, tag_pos), 0.08)
        cam_R = np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])    # optical z straight down, x along base x
        rc = RenderedCamera(r.xml_path, tag, INTR, hide_arm=True)
        try:
            obs = rc.observe(cam_pos, cam_R)
            assert obs.detection is not None, "tag not detected in the render"
            rng = np.linalg.norm(obs.detection.t_cam)
            assert abs(rng - 0.5) < 0.01, rng                                 # range within 1 cm at 0.5 m
            geo = SyntheticCamera(rc.intr, sigma_px=0.0).observe(cam_pos, cam_R, tag)
            c_render = np.mean(obs.detection.corners, axis=0); c_geo = np.mean(geo["corners"], axis=0)
            assert np.linalg.norm(c_render - c_geo) < 2.0, (c_render, c_geo)  # centre agrees with the geometric projection
        finally:
            rc.close()
    finally:
        r.close()
