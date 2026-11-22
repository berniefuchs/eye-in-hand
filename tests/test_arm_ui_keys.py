"""Operator UI key handling via UiState (no terminal needed)."""
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, "scripts")
import arm_supervisor as mod  # noqa: E402


class StubSup:
    def __init__(self):
        self.unlocked = {"hold"}
        self.calls = []
        self.traj = None
        self.events = []
        self.soft_stop_requested = False

    def unlock(self, m, src):
        self.unlocked.add(m); self.calls.append(("unlock", m, src)); return True, ""

    def lock(self, m, src):
        self.unlocked.discard(m); self.calls.append(("lock", m, src)); return True, ""

    def request_mode(self, m, src):
        self.calls.append(("mode", m, src))
        if m not in self.unlocked:
            return False, f"mode {m} is not unlocked"
        if m == "park":
            self.events.append("12:00:00.000 mode: hold (park finished)")
        return True, f"mode {m}"

    def load_trajectory(self, path, src):
        self.traj = Path(path).stem; self.calls.append(("load", self.traj, src)); return True, "loaded"

    def preview(self, path, src):
        self.calls.append(("preview", None, src))
        return {"ok": True, "clean": True, "trajectory": self.traj, "total_s": 4.0, "peak_joint_vel_rad_s": 0.1,
                "min_joint_margin_rad": 0.5, "ee_min_m": [0, 0, 0.1], "ee_max_m": [0, 0, 0.2], "safety_interventions": {}}

    def status(self):
        return {"mode": "hold", "pending_trajectory": self.traj, "events": list(self.events)}


def make(tmp_path=None):
    sup = StubSup(); stop = threading.Event()
    d = tmp_path or Path("configs/trajectories")
    return sup, stop, mod.UiState(sup, d, stop)


def test_locked_mode_prompts_then_unlocks_on_uppercase():
    sup, stop, ui = make()
    ui.key("f")
    assert ui.pending == ("unlock_enter", "float") and "press F" in ui.prompt.lower() or "Press F" in ui.prompt
    ui.key("F")
    assert "float" in sup.unlocked and ("mode", "float", "ui") in sup.calls and not ui.msg_bad


def test_locked_mode_prompt_cancel():
    sup, stop, ui = make()
    ui.key("a"); ui.key("x")
    assert "active" not in sup.unlocked and ("mode", "active", "ui") not in sup.calls and "cancelled" in ui.msg


def test_scripted_without_trajectory_gives_reason():
    sup, stop, ui = make()
    ui.key("S"); ui.key("s")
    assert ("mode", "scripted", "ui") not in sup.calls and "press l" in ui.msg and ui.msg_bad


def test_picker_loads_and_previews(tmp_path):
    (tmp_path / "a.yaml").write_text("waypoints: []"); (tmp_path / "b.yaml").write_text("waypoints: []")
    sup, stop, ui = make(tmp_path)
    ui.key("l")
    assert ui.pending == ("pick", "") and "1=a" in ui.prompt and "2=b" in ui.prompt
    ui.key("2")
    assert ("load", "b", "ui") in sup.calls and ("preview", None, "ui") in sup.calls and "CLEAN" in ui.msg
    ui.key("S"); ui.key("s")
    assert ("mode", "scripted", "ui") in sup.calls


def test_quit_here_and_cancel():
    sup, stop, ui = make()
    ui.key("q"); ui.key("n")
    assert not stop.is_set() and "cancelled" in ui.msg
    ui.key("q"); ui.key("y")
    assert stop.is_set()


def test_quit_park_then_off():
    sup, stop, ui = make()
    ui.key("q"); ui.key("p")
    assert ("unlock", "park", "ui") in sup.calls and ("mode", "park", "ui") in sup.calls and ui.quit_after_park
    assert not stop.is_set()
    ui.tick(sup.status())          # park finished -> hold event present
    assert stop.is_set() and sup.soft_stop_requested


def test_quit_soft_here():
    sup, stop, ui = make()
    ui.key("q"); ui.key("s")
    assert stop.is_set() and sup.soft_stop_requested


def test_unlock_via_socket_is_refused():
    from eih.arm_supervisor import ArmSupervisor
    sup = ArmSupervisor.__new__(ArmSupervisor)
    sup.unlocked = {"hold"}; sup._lock = threading.RLock(); sup.events = []; sup._events_f = open("/dev/null", "w"); sup._on_event = []
    ok, msg = sup.unlock("float", "client")
    assert not ok and "operator UI" in msg and "float" not in sup.unlocked
