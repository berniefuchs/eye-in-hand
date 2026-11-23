import json

import numpy as np

from eih.camera import Intrinsics
from eih.frames import matrix_to_quat_xyzw, rpy_to_matrix
from eih.session import Session
from eih.sim_camera import SyntheticCamera, Tag

INTR = Intrinsics(fx=953.6, fy=953.6, cx=966.9, cy=598.9, width=1920, height=1200)


def facing_camera(cam_pos, tag_pos):
    z = cam_pos - tag_pos; z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def test_synthetic_range_matches_distance_when_facing():
    cam_pos = np.array([0.0, 0.0, 0.3]); tag_pos = np.array([0.5, 0.0, 0.3])
    cam_R = np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]])     # optical z along +x, x right (-y), y down (-z)
    tag = Tag(7, tag_pos, facing_camera(cam_pos, tag_pos), 0.08)
    obs = SyntheticCamera(INTR, sigma_px=0.0).observe(cam_pos, cam_R, tag)
    assert obs is not None
    assert abs(np.linalg.norm(obs["t_cam"]) - 0.5) < 1e-3
    assert abs(obs["t_cam"][2] - 0.5) < 1e-3 and abs(obs["t_cam"][0]) < 1e-6
    c = np.mean(obs["corners"], axis=0); assert abs(c[0] - INTR.cx) < 1e-6 and abs(c[1] - INTR.cy) < 1e-6


def test_synthetic_invisible_behind_or_outside():
    cam_pos = np.array([0.0, 0.0, 0.3]); cam_R = np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    behind = Tag(7, np.array([-0.5, 0, 0.3]), np.eye(3), 0.08)
    assert SyntheticCamera(INTR).observe(cam_pos, cam_R, behind) is None
    far_side = Tag(7, np.array([0.5, 2.0, 0.3]), facing_camera(cam_pos, np.array([0.5, 2.0, 0.3])), 0.08)
    assert SyntheticCamera(INTR).observe(cam_pos, cam_R, far_side) is None


def test_session_interpolates_camera_pose(tmp_path):
    t0 = 1_000_000_000_000
    rows = []
    for k in range(11):
        R = rpy_to_matrix(0, 0, 0.1 * k)
        rows.append({"t": "x", "host_ts_ns": t0 + k * 20_000_000, "tick": k, "mode": "hold", "q": [0] * 7, "q_cmd": None, "ee": None,
                     "cam_pos": [0.01 * k, 0.0, 0.2], "cam_quat_xyzw": matrix_to_quat_xyzw(R).tolist(), "safety": []})
    (tmp_path / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    cam = [{"image_ts_ns": t0 + 50_000_000, "host_ts_ns": t0 + 90_000_000, "frame": 0, "latency_ms": 1.0,
            "tags": [{"id": 7, "t_cam": [0, 0, 0.5], "corners": [[0, 0], [10, 0], [10, 10], [0, 10]]}]}]
    (tmp_path / "camera.jsonl").write_text(json.dumps(cam[0]) + "\n")
    (tmp_path / "camera_info.json").write_text(json.dumps({"intrinsics": {"fx": 953.6, "fy": 953.6, "cx": 966.9, "cy": 598.9, "width": 1920, "height": 1200}}))
    s = Session.load(tmp_path)
    ms = s.measurements()
    assert len(ms) == 1
    m = ms[0]
    assert np.allclose(m.cam_pos, [0.025, 0.0, 0.2])                     # halfway between tick 2 and 3
    assert np.allclose(m.cam_R, rpy_to_matrix(0, 0, 0.25), atol=2e-3)     # yaw interpolated
    assert np.allclose(m.pixel, [5.0, 5.0]) and abs(m.range_m - 0.5) < 1e-9
