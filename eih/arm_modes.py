"""Arm modes: each produces joint targets for the supervisor's tick, or None.

A mode never talks to the robot. The supervisor calls ``enter`` with the current
joint vector, then ``tick`` every cycle; a returned target goes through the
safety filter. ``None`` means "send nothing this tick" (used by float, where
i2rt's gravity compensation carries the arm).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

N_ARM = 6


class Mode:
    name = "base"
    holds_pose = True          # False: the robot is in i2rt's gravity-comp idle

    def enter(self, q: np.ndarray) -> None:
        self.q_enter = np.asarray(q, float).copy()

    def tick(self, q: np.ndarray, dt: float) -> np.ndarray | None:
        return None

    def done(self) -> bool:
        return False

    def status(self) -> dict[str, Any]:
        return {}


class IdleMode(Mode):
    """Motors disabled (only valid before enable / after park)."""

    name = "idle"
    holds_pose = False


class HoldMode(Mode):
    name = "hold"

    def tick(self, q: np.ndarray, dt: float) -> np.ndarray | None:
        return self.q_enter.copy()


class FloatMode(Mode):
    """Gravity compensation only; the arm can be guided by hand."""

    name = "float"
    holds_pose = False

    def tick(self, q: np.ndarray, dt: float) -> np.ndarray | None:
        return None


def min_jerk(alpha: float) -> float:
    a = min(max(alpha, 0.0), 1.0)
    return 10 * a**3 - 15 * a**4 + 6 * a**5


@dataclass
class Trajectory:
    name: str
    waypoints: list[tuple[np.ndarray, float]]   # (6 joint angles, duration_s)
    relative: bool

    @classmethod
    def load(cls, path: str | Path) -> "Trajectory":
        import yaml

        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        relative = bool(d.get("relative", False))
        wps: list[tuple[np.ndarray, float]] = []
        for i, w in enumerate(d.get("waypoints", [])):
            key = "dq" if relative else "q"
            if key not in w:
                raise ValueError(f"{p}: waypoint {i} needs '{key}' ({'relative' if relative else 'absolute'} trajectory)")
            v = np.asarray(w[key], float)
            if v.shape != (N_ARM,):
                raise ValueError(f"{p}: waypoint {i} must have {N_ARM} values, got {v.shape}")
            dur = float(w.get("duration_s", 2.0))
            if dur <= 0:
                raise ValueError(f"{p}: waypoint {i} duration must be > 0")
            wps.append((v, dur))
        if not wps:
            raise ValueError(f"{p}: no waypoints")
        return cls(name=str(d.get("name", p.stem)), waypoints=wps, relative=relative)

    def total_s(self) -> float:
        return float(sum(d for _, d in self.waypoints))

    def sample(self, q_start: np.ndarray, t: float) -> np.ndarray:
        """Arm joint target (6,) at time t since start; holds the last waypoint afterwards."""
        q_start = np.asarray(q_start, float)[:N_ARM]
        prev = q_start.copy()
        elapsed = 0.0
        for v, dur in self.waypoints:
            goal = q_start + v if self.relative else v
            if t < elapsed + dur:
                a = min_jerk((t - elapsed) / dur)
                return prev + a * (goal - prev)
            prev = goal
            elapsed += dur
        return prev


class ScriptedMode(Mode):
    name = "scripted"

    def __init__(self, traj: Trajectory) -> None:
        self.traj = traj
        self.t0: float | None = None

    def enter(self, q: np.ndarray) -> None:
        super().enter(q)
        self.t0 = time.monotonic()

    def elapsed(self) -> float:
        return 0.0 if self.t0 is None else time.monotonic() - self.t0

    def tick(self, q: np.ndarray, dt: float) -> np.ndarray | None:
        target = self.q_enter.copy()
        target[:N_ARM] = self.traj.sample(self.q_enter, self.elapsed())
        return target

    def done(self) -> bool:
        return self.elapsed() >= self.traj.total_s()

    def status(self) -> dict[str, Any]:
        return {"trajectory": self.traj.name, "t": round(self.elapsed(), 2), "total_s": self.traj.total_s()}


class ActiveMode(Mode):
    """External controller streams joint velocities; integrated here, watchdog-protected.

    The supervisor feeds ``set_velocity`` from the command socket. If no command
    arrives within ``watchdog_s`` the supervisor leaves this mode for hold.
    """

    name = "active"

    def __init__(self, watchdog_s: float, grace_s: float = 1.0) -> None:
        self.watchdog_s = float(watchdog_s)
        self.grace_s = float(grace_s)
        self._lock = threading.Lock()
        self._qdot = np.zeros(N_ARM)
        self._last_cmd: float | None = None
        self._deadline: float = 0.0
        self._q_target: np.ndarray | None = None

    def enter(self, q: np.ndarray) -> None:
        super().enter(q)
        with self._lock:
            self._qdot[:] = 0.0
            self._last_cmd = None
            self._deadline = time.monotonic() + self.grace_s   # first command must arrive within grace_s
            self._q_target = self.q_enter.copy()

    def set_velocity(self, qdot: np.ndarray) -> None:
        v = np.asarray(qdot, float)
        if v.shape != (N_ARM,):
            raise ValueError(f"velocity must have {N_ARM} values")
        with self._lock:
            self._qdot = v.copy()
            self._last_cmd = time.monotonic()
            self._deadline = self._last_cmd + self.watchdog_s

    def starved(self) -> bool:
        with self._lock:
            return time.monotonic() > self._deadline

    def tick(self, q: np.ndarray, dt: float) -> np.ndarray | None:
        with self._lock:
            if self._q_target is None:
                self._q_target = np.asarray(q, float).copy()
            if self._last_cmd is not None and (time.monotonic() - self._last_cmd) <= self.watchdog_s:
                self._q_target[:N_ARM] = self._q_target[:N_ARM] + self._qdot * dt
            return self._q_target.copy()

    def resync(self, q_sent: np.ndarray) -> None:
        """Keep the integrator on the safety-filtered target so clamps do not wind up."""
        with self._lock:
            self._q_target = np.asarray(q_sent, float).copy()

    def status(self) -> dict[str, Any]:
        with self._lock:
            age = None if self._last_cmd is None else round(time.monotonic() - self._last_cmd, 3)
        return {"cmd_age_s": age, "qdot": self._qdot.round(3).tolist()}
