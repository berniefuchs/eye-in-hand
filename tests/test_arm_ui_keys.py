"""UI key handling with a stub curses screen (no terminal needed)."""
import threading
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, "scripts")


class StubSup:
    def __init__(self):
        self.unlocked = {"hold"}
        self.calls = []

    def unlock(self, m, src):
        self.unlocked.add(m); self.calls.append(("unlock", m, src)); return True, ""

    def lock(self, m, src):
        self.unlocked.discard(m); self.calls.append(("lock", m, src)); return True, ""

    def request_mode(self, m, src):
        self.calls.append(("mode", m, src)); return True, ""

    def status(self):
        return {"sim": True, "mode": "hold", "mode_status": {}, "unlocked": sorted(self.unlocked), "q": [0.0] * 7,
                "q_cmd": [0.0] * 7, "ee_pos": [0.2, 0, 0.2], "safety_last": [], "safety_counts": {}, "tick": 1,
                "rate_hz": 50.0, "jitter_ms": 0.1, "read_failures": 0, "pending_trajectory": None,
                "session_dir": "x", "events": [], "errors": []}


class StubScreen:
    def __init__(self, keys):
        self.keys = list(keys)

    def nodelay(self, _): pass
    def getch(self):
        return ord(self.keys.pop(0)) if self.keys else -1
    def erase(self): pass
    def refresh(self): pass
    def getmaxyx(self): return (40, 120)
    def addstr(self, *a): pass


def run_ui(keys):
    import curses
    curses.curs_set = lambda *_: None  # type: ignore[assignment]
    import arm_supervisor as mod
    sup = StubSup()
    stop = threading.Event()
    scr = StubScreen(keys)
    # stop after keys are consumed: wrap getch
    orig = scr.getch
    def getch():
        if not scr.keys:
            stop.set()
        return orig()
    scr.getch = getch
    mod.ui_loop(scr, sup, 200.0, stop)
    return sup


def test_mode_keys_and_unlock_toggle():
    sup = run_ui(["F", "f", " ", "F", "f"])
    assert ("unlock", "float", "ui") in sup.calls
    assert ("mode", "float", "ui") in sup.calls
    assert ("mode", "hold", "ui") in sup.calls          # SPACE
    assert ("lock", "float", "ui") in sup.calls         # second F toggles it off
    assert sup.calls[-1] == ("mode", "float", "ui")     # request still goes to supervisor, which refuses locked modes


def test_quit_needs_confirmation():
    sup = run_ui(["q", "n", "h"])
    assert ("mode", "hold", "ui") in sup.calls          # 'h' after a cancelled quit still works


def test_unlock_via_socket_is_refused():
    from pathlib import Path
    from eih.arm_supervisor import ArmSupervisor
    # pure authority check without a robot: call the method on a bare instance
    sup = ArmSupervisor.__new__(ArmSupervisor)
    sup.unlocked = {"hold"}; sup._lock = threading.RLock(); sup.events = []; sup._events_f = open("/dev/null", "w"); sup._on_event = []
    ok, msg = sup.unlock("float", "client")
    assert not ok and "operator UI" in msg and "float" not in sup.unlocked
