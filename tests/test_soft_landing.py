"""Soft landing on a fake 'real' robot: gains ramp to zero, zero torque before close."""
import threading
import time
from pathlib import Path

import numpy as np

from eih.arm_supervisor import ArmSupervisor, RobotAdapter


class FakeRealRobot:
    def __init__(self):
        self._kp = np.array([10.0] * 6 + [5.0])
        self._kd = np.array([1.0] * 6 + [0.5])
        self.gravity_comp_factor = np.ones(7)
        self.q = np.array([-1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.log = []
        self.xml_path = None

    def num_dofs(self): return 7
    def get_joint_pos(self): return self.q.copy()
    def command_joint_pos(self, q): self.log.append(("cmd", np.asarray(q).copy()))
    def enter_gravity_comp_idle(self): self.log.append(("float", None))
    def update_kp_kd(self, kp, kd):
        self._kp, self._kd = kp.copy(), kd.copy()
        self.log.append(("gains", (kp.copy(), kd.copy(), np.asarray(self.gravity_comp_factor).copy())))
    def enter_zero_torque_idle(self): self.log.append(("zero_torque", None))
    def close(self): self.log.append(("close", None))


def test_soft_landing_ramps_gains_then_zero_torque_then_close(tmp_path):
    robot = FakeRealRobot()
    ad = RobotAdapter(robot, is_sim=False)
    # bypass the MuJoCo FK (no xml): build the object manually with a stub safety filter
    sup = ArmSupervisor.__new__(ArmSupervisor)
    cfg = {"supervisor": {"tick_rate_hz": 100, "soft_landing_s": 0.2, "settle_s": 0.05, "log_dir": str(tmp_path)}}
    # minimal init without FK
    from eih.arm_safety import SafetyFilter, SafetyLimits
    import eih.arm_supervisor as m
    sup.cfg = cfg; sup.adapter = ad; sup.repo_root = tmp_path
    sup.rate = 100.0; sup.dt = 0.01; sup.watchdog_s = 0.25; sup.active_grace_s = 1.0; sup.read_fail_limit = 5
    sup.park_move_s = 1.0; sup.soft_landing_s = 0.2; sup.settle_s = 0.05; sup.soft_stop_requested = False; sup.rest_pose = None
    sup.park_pose_cfg = None; sup.scripted_dir = tmp_path; sup.last_preview = None
    lim = SafetyLimits(np.full(6, -3.0), np.full(6, 3.0), 0.05, 2.0, np.array([-2, -2, -2.0]), np.array([2, 2, 2.0]))
    sup.safety = SafetyFilter(lim, None); sup.fk = type("FK", (), {"site_pos": staticmethod(lambda q: np.zeros(3))})()
    sup._lock = threading.RLock(); sup.mode = m.IdleMode(); sup.mode_label = "idle"; sup.unlocked = {"hold"}
    sup.pending_traj = None; sup.q = None; sup.q_sent = None; sup.q_start = None; sup.ee_pos = None
    sup.last_safety = []; sup.safety_counts = {}; sup.read_failures = 0
    from collections import deque
    sup.errors = deque(maxlen=20); sup.events = deque(maxlen=200); sup.tick_count = 0; sup.tick_jitter_ms = 0.0; sup.actual_rate = 0.0
    sup._stop = threading.Event(); sup._thread = None; sup._on_event = []
    sup.session_dir = tmp_path / "s"; sup.session_dir.mkdir()
    sup._state_f = (sup.session_dir / "state.jsonl").open("w"); sup._events_f = (sup.session_dir / "events.jsonl").open("w")

    sup.start(); time.sleep(0.1)
    sup.stop(soft=True)
    kinds = [k for k, _ in robot.log]
    gains = [v for k, v in robot.log if k == "gains"]
    assert len(gains) >= 10, "gain ramp should take many steps"
    kps = [g[0][:6].max() for g in gains]
    assert kps[0] < 10.0 and all(a >= b for a, b in zip(kps, kps[1:])) and kps[-1] == 0.0   # monotone ramp to zero
    assert all(g[0][6] == 5.0 for g in gains), "gripper gains untouched"
    gs = [g[2][:6].max() for g in gains]
    assert gs[0] < 1.0 and all(a >= b for a, b in zip(gs, gs[1:])) and gs[-1] == 0.0, "gravity comp ramps to zero"
    assert all(g[2][6] == 1.0 for g in gains), "gripper gravity factor untouched"
    assert min(g[1][:6].min() for g in gains[:-1]) >= 0.3, "damping stays until the end"
    assert kinds.index("zero_torque") < kinds.index("close")
    assert kinds.index("gains") < kinds.index("zero_torque")
    assert sup.rest_pose is not None and sup.mode_label == "idle"
