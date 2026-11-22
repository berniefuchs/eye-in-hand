import numpy as np
import pytest

from eih.arm_modes import Trajectory, min_jerk
from eih.arm_safety import N_ARM, SafetyFilter, SafetyLimits


def limits(**kw):
    base = dict(joint_lo=np.full(N_ARM, -1.0), joint_hi=np.full(N_ARM, 1.0), max_step=0.02, max_vel=1.0,
                box_lo=np.array([-1, -1, 0.0]), box_hi=np.array([1, 1, 1.0]))
    base.update(kw)
    return SafetyLimits(**base)


class FakeFK:
    def __init__(self, z):
        self.z = z

    def site_pos(self, q):
        return np.array([0.1, 0.0, self.z])


def test_pass_through_when_small_step():
    f = SafetyFilter(limits(), None)
    q = np.zeros(7)
    t = q.copy(); t[1] = 0.01; t[6] = 0.5
    r = f.apply(q, t, 0.02)
    assert not r.intervened
    assert np.allclose(r.q_safe, t)


def test_joint_limit_clamp():
    f = SafetyFilter(limits(), None)
    q = np.full(7, 0.99)
    t = q.copy(); t[0] = 1.5
    r = f.apply(q, t, 0.02)
    assert r.clamped_joint_limit and r.q_safe[0] == pytest.approx(1.0)


def test_step_and_velocity_clamp():
    f = SafetyFilter(limits(), None)
    q = np.zeros(7)
    t = q.copy(); t[2] = 0.5
    r = f.apply(q, t, 0.02)
    assert r.clamped_step and r.clamped_vel
    assert r.q_safe[2] == pytest.approx(0.02)
    # slower tick: velocity bound (1 rad/s * 0.005 s) is tighter than max_step
    r2 = f.apply(q, t, 0.005)
    assert r2.q_safe[2] == pytest.approx(0.005)


def test_gripper_untouched():
    f = SafetyFilter(limits(), None)
    q = np.zeros(7)
    t = q.copy(); t[6] = 5.0
    r = f.apply(q, t, 0.02)
    assert r.q_safe[6] == 5.0 and not r.intervened


def test_box_violation_holds_position():
    f = SafetyFilter(limits(), FakeFK(z=-0.1))
    q = np.zeros(7)
    t = q.copy(); t[1] = 0.01
    r = f.apply(q, t, 0.02)
    assert r.box_violation and np.allclose(r.q_safe[:N_ARM], q[:N_ARM])


def test_min_jerk_endpoints():
    assert min_jerk(0.0) == 0.0 and min_jerk(1.0) == 1.0 and 0.49 < min_jerk(0.5) < 0.51


def test_trajectory_relative_sampling(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text("relative: true\nwaypoints:\n  - {dq: [0,0.2,0,0,0,0], duration_s: 1.0}\n  - {dq: [0,0,0,0,0,0], duration_s: 1.0}\n")
    tr = Trajectory.load(p)
    q0 = np.ones(7) * 0.3
    assert tr.total_s() == 2.0
    assert np.allclose(tr.sample(q0, 0.0), q0[:6])
    assert tr.sample(q0, 1.0)[1] == pytest.approx(0.5)
    assert np.allclose(tr.sample(q0, 5.0), q0[:6])  # holds last waypoint


def test_trajectory_rejects_bad_shape(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("waypoints:\n  - {q: [0,0,0], duration_s: 1.0}\n")
    with pytest.raises(ValueError):
        Trajectory.load(p)


def test_outside_band_can_stay_but_not_go_further():
    f = SafetyFilter(limits(), None)
    q = np.zeros(7); q[1] = -1.02          # already 0.02 outside the lower limit
    hold = q.copy()
    r = f.apply(q, hold, 0.02)
    assert not r.intervened and r.q_safe[1] == pytest.approx(-1.02)   # holding there is fine
    out = q.copy(); out[1] = -1.03
    r2 = f.apply(q, out, 0.02)
    assert r2.clamped_joint_limit and r2.q_safe[1] == pytest.approx(-1.02)  # no further out
    back = q.copy(); back[1] = -1.0
    r3 = f.apply(q, back, 0.02)
    assert not r3.clamped_joint_limit and r3.q_safe[1] == pytest.approx(-1.0)  # moving in is fine


def test_allowed_pose_widens_band():
    f = SafetyFilter(limits(), None)
    f.allow_pose(np.array([0, -1.04, 0, 0, 0, 0, 0.0]))     # start pose beyond the margin
    q = np.zeros(7); q[1] = -0.9
    t = q.copy(); t[1] = -0.91                              # heading back towards -1.04 in small steps
    assert not f.apply(q, t, 0.02).clamped_joint_limit
    q[1] = -1.03; t[1] = -1.04
    assert not f.apply(q, t, 0.02).clamped_joint_limit      # may reach the allowed pose exactly
    t[1] = -1.05
    assert f.apply(q, t, 0.02).clamped_joint_limit          # but not beyond it
