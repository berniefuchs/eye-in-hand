import sys
import numpy as np
import pytest

pytest.importorskip("mujoco")
sys.path.insert(0, "scripts")
from arm_supervisor import build_sim_robot  # noqa: E402
from eih.arm_safety import ForwardKinematics  # noqa: E402
from eih.camera import Intrinsics  # noqa: E402
from eih.config import load_config  # noqa: E402
from eih.frames import rpy_to_matrix  # noqa: E402
from eih.gaze import CameraJacobian, GazeController, GazeGains  # noqa: E402
from eih.sim_camera import SyntheticCamera, Tag  # noqa: E402

INTR = Intrinsics(fx=953.6, fy=953.6, cx=966.9, cy=598.9, width=1920, height=1200)
Q0 = np.array([0.0, 2.2, 1.8, 0.0, 0.0, 0.0, 1.0])


@pytest.fixture(scope="module")
def setup():
    sup = load_config("configs/arm.yaml")
    r = build_sim_robot(load_config()["arm"], None)
    fk = ForwardKinematics(r.xml_path, "grasp_site")
    cam = sup["camera"]
    jac = CameraJacobian(fk, cam["body"], np.array(cam["t_body_cam"]), rpy_to_matrix(*cam["rpy_body_cam"]))
    yield fk, jac
    r.close()


def tag_ahead(jac, dist=0.45):
    c, R = jac.pose(Q0)
    pos = c + R[:, 2] * dist
    z = (c - pos) / np.linalg.norm(c - pos); x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
    return Tag(7, pos, np.column_stack([x, np.cross(z, x), z]), 0.08)


def test_jacobian_matches_finite_differences(setup):
    fk, jac = setup
    Jv, Jw, c, R = jac.jacobians(Q0)
    eps = 1e-6
    for j in range(6):
        dq = np.zeros(7); dq[j] = eps
        c2, R2 = jac.pose(Q0 + dq)
        assert np.allclose((c2 - c) / eps, Jv[:, j], atol=1e-4)
        dR = (R2 - R) / eps @ R.T                     # skew(omega) for a small rotation
        w = np.array([dR[2, 1], dR[0, 2], dR[1, 0]])
        assert np.allclose(w, Jw[:, j], atol=1e-4)


def test_gaze_law_reduces_pixel_error(setup):
    fk, jac = setup
    ctrl = GazeController(jac, INTR, GazeGains(amplitude_m=0.0))     # gaze only
    tag = tag_ahead(jac)
    tag.pos = tag.pos + jac.pose(Q0)[1] @ np.array([0.08, -0.05, 0.0])   # off-centre target
    cam = SyntheticCamera(INTR, sigma_px=0.0)
    q = Q0.copy(); dt = 0.02
    e0 = None
    for k in range(150):
        c, R = jac.pose(q)
        obs = cam.observe(c, R, tag); assert obs is not None
        px = np.mean(obs["corners"], axis=0)
        e = np.linalg.norm(ctrl.pixel_error(px))
        e0 = e if e0 is None else e0
        q[:6] += ctrl.step(q, px, k * dt, range_m=float(np.linalg.norm(obs["t_cam"]))) * dt
    assert e < 0.02 * e0, (e0, e)                                        # centred within 3 s


def test_excitation_lives_in_the_gaze_null_space(setup):
    fk, jac = setup
    ctrl = GazeController(jac, INTR, GazeGains(amplitude_m=0.1, damping=1e-3))
    px = np.array([INTR.cx, INTR.cy])                                   # tag already centred -> w_des = 0
    qdot = ctrl.step(Q0, px, 0.0)                                       # excitation only
    Jv, Jw, c, R = jac.jacobians(Q0)
    J_g = (R.T @ Jw)[:2]
    assert np.linalg.norm(qdot) > 0.05                                  # the arm does move ...
    assert np.linalg.norm(J_g @ qdot) < 1e-2 * np.linalg.norm(qdot)     # ... without rotating the camera's gaze axes
    v = Jv @ qdot
    v_des = R[:, 0] * (0.1 * 2 * np.pi * 0.25)                          # requested excitation velocity across the line of sight
    assert np.linalg.norm(v - v_des) < 0.05 * np.linalg.norm(v_des)     # achieved, not merely approximated


def test_lost_tag_gives_zero(setup):
    fk, jac = setup
    ctrl = GazeController(jac, INTR)
    assert np.allclose(ctrl.step(Q0, None, 0.0), 0.0)
