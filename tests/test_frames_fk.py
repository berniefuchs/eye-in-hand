import numpy as np
import pytest

from eih.frames import compose, matrix_to_quat_xyzw, quat_wxyz_to_matrix, rpy_to_matrix


def test_rpy_identity_and_yaw():
    assert np.allclose(rpy_to_matrix(0, 0, 0), np.eye(3))
    R = rpy_to_matrix(0, 0, np.pi / 2)
    assert np.allclose(R @ np.array([1, 0, 0]), [0, 1, 0], atol=1e-12)


def test_quat_roundtrip():
    for rpy in [(0.3, -0.2, 1.1), (3.0, 0.1, -2.9), (0, np.pi / 2, 0)]:
        R = rpy_to_matrix(*rpy)
        x, y, z, w = matrix_to_quat_xyzw(R)
        assert np.allclose(quat_wxyz_to_matrix([w, x, y, z]), R, atol=1e-9)


def test_compose():
    p, R = compose([1, 0, 0], rpy_to_matrix(0, 0, np.pi / 2), [1, 0, 0], np.eye(3))
    assert np.allclose(p, [1, 1, 0], atol=1e-12)


def test_body_pose_matches_site_pos():
    pytest.importorskip("mujoco")
    import sys
    sys.path.insert(0, "scripts")
    from arm_supervisor import build_sim_robot
    from eih.arm_safety import ForwardKinematics
    from eih.config import load_config
    r = build_sim_robot(load_config()["arm"], None)
    try:
        fk = ForwardKinematics(r.xml_path, "grasp_site")
        q = np.array([0.3, 0.4, 0.5, -0.2, 0.1, 0.6, 0.0])
        p_site = fk.site_pos(q)
        p_body, R_body = fk.body_pose(q, "gripper")
        # the grasp site belongs to the gripper body: it is at a fixed offset in that body's frame
        off = R_body.T @ (p_site - p_body)
        q2 = np.array([-1.0, 0.2, 1.0, 0.5, -0.4, -0.6, 0.0])
        p_site2 = fk.site_pos(q2)
        p_body2, R_body2 = fk.body_pose(q2, "gripper")
        assert np.allclose(R_body2.T @ (p_site2 - p_body2), off, atol=1e-9)
        assert abs(np.linalg.det(R_body) - 1) < 1e-9
        assert len(fk.all_body_poses(q)) == 9
    finally:
        r.close()
