"""Arm supervisor: the single owner of the YAM, with modes, safety filter, logging and a command socket.

Authority model: a mode can be entered through the command socket only if the
operator unlocked it in the terminal UI (or, in simulation, on the command
line). ``hold`` is always allowed. Unlocking is never possible through the
socket. See ARM.md.

SAFETY: constructing the real robot enables the motors (see eih.arm). Camera
and estimator code must never import this module.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from eih.arm_modes import N_ARM, ActiveMode, FloatMode, HoldMode, IdleMode, Mode, ScriptedMode, Trajectory
from eih.arm_safety import ForwardKinematics, SafetyFilter, SafetyLimits
from eih.frames import compose, matrix_to_quat_xyzw, rpy_to_matrix

MODES = ("hold", "float", "scripted", "active", "park")
ALWAYS_ALLOWED = {"hold"}


def jetson_stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class RobotAdapter:
    """Uniform face over i2rt's SimRobot and MotorChainRobot."""

    def __init__(self, robot: Any, is_sim: bool) -> None:
        self.robot = robot
        self.is_sim = is_sim
        self.xml_path: str | None = getattr(robot, "xml_path", None)
        self.n_dofs = int(robot.num_dofs())

    def read_q(self) -> np.ndarray:
        return np.asarray(self.robot.get_joint_pos(), float).copy()

    def command(self, q: np.ndarray) -> None:
        self.robot.command_joint_pos(np.asarray(q, float))

    def enter_float(self) -> None:
        if self.is_sim:
            self.robot.enable_gravity_comp()
        else:
            self.robot.enter_gravity_comp_idle()

    def leave_float(self, q: np.ndarray) -> None:
        self.command(q)  # PD hold at q; on the sim this also pauses physics

    def close(self) -> None:
        self.robot.close()


class ArmSupervisor:
    def __init__(self, arm_cfg: dict[str, Any], adapter: RobotAdapter, repo_root: Path) -> None:
        self.cfg = arm_cfg
        self.adapter = adapter
        self.repo_root = repo_root
        sup = arm_cfg.get("supervisor", {})
        self.rate = float(sup.get("tick_rate_hz", 50))
        self.dt = 1.0 / self.rate
        self.watchdog_s = float(sup.get("watchdog_s", 0.25))
        self.active_grace_s = float(sup.get("active_grace_s", 1.0))
        self.read_fail_limit = int(sup.get("read_fail_limit", 5))
        self.park_move_s = float(sup.get("park_move_s", 4.0))
        self.soft_landing_s = float(sup.get("soft_landing_s", 3.0))
        self.settle_s = float(sup.get("settle_s", 0.5))
        self.soft_stop_requested = False
        self.rest_pose: np.ndarray | None = None
        self.park_pose_cfg = sup.get("park_pose")
        self.scripted_dir = repo_root / str(arm_cfg.get("modes", {}).get("scripted_dir", "configs/trajectories"))
        cam = arm_cfg.get("camera", {})
        self.camera_body = str(cam.get("body", "gripper"))
        self.t_body_cam = np.asarray(cam.get("t_body_cam", [0, 0, 0]), float)
        self.R_body_cam = rpy_to_matrix(*[float(v) for v in cam.get("rpy_body_cam", [0, 0, 0])])
        self.cam_pose: tuple[np.ndarray, np.ndarray] | None = None
        self.rerun: Any = None          # ArmRerunLogger when --rerun
        self.last_preview: dict[str, Any] | None = None

        fk = ForwardKinematics(adapter.xml_path, str(arm_cfg.get("safety", {}).get("ee_site", "grasp_site"))) if adapter.xml_path else None
        if fk is None:
            raise RuntimeError("robot has no xml_path; cannot build the safety filter")
        self.fk = fk
        self.safety = SafetyFilter(SafetyLimits.from_config(arm_cfg.get("safety", {}), fk.joint_lo, fk.joint_hi), fk)

        self._lock = threading.RLock()
        self.mode: Mode = IdleMode()
        self.mode_label = "idle"
        self.unlocked: set[str] = set(ALWAYS_ALLOWED)
        self.pending_traj: Trajectory | None = None
        self.q: np.ndarray | None = None
        self.q_sent: np.ndarray | None = None
        self.q_start: np.ndarray | None = None
        self.ee_pos: np.ndarray | None = None
        self.last_safety: list[str] = []
        self.safety_counts: dict[str, int] = {}
        self.read_failures = 0
        self.errors: deque[str] = deque(maxlen=20)
        self.events: deque[dict[str, Any]] = deque(maxlen=200)
        self.tick_count = 0
        self.tick_jitter_ms = 0.0
        self.actual_rate = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._on_event: list[Callable[[dict[str, Any]], None]] = []

        log_dir = repo_root / str(sup.get("log_dir", "data"))
        self.session_dir = log_dir / f"arm_{datetime.now().strftime('%Y%m%d_%H%M%S')}{'_sim' if adapter.is_sim else ''}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._state_f = (self.session_dir / "state.jsonl").open("w", encoding="utf-8")
        self._events_f = (self.session_dir / "events.jsonl").open("w", encoding="utf-8")

    # ---------------------------------------------------------------- events / log

    def event(self, kind: str, msg: str, source: str = "supervisor", **extra: Any) -> None:
        rec = {"t": jetson_stamp(), "host_ts_ns": time.time_ns(), "kind": kind, "msg": msg, "source": source, **extra}
        with self._lock:
            self.events.append(rec)
            self._events_f.write(json.dumps(rec) + "\n")
            self._events_f.flush()
        for cb in list(self._on_event):
            try:
                cb(rec)
            except Exception:
                pass

    def error(self, msg: str) -> None:
        self.errors.append(f"{jetson_stamp()} {msg}")
        self.event("error", msg)

    # ---------------------------------------------------------------- lifecycle

    def start(self) -> None:
        q = self.adapter.read_q()
        with self._lock:
            self.q = q
            self.q_start = q.copy()
            self.q_sent = q.copy()
            self.safety.allow_pose(q)                      # the pose we were found in is always reachable
            if self.park_pose_cfg is not None:
                self.safety.allow_pose(np.asarray(self.park_pose_cfg, float))
        self._enter_hold(q, reason="startup")
        self._thread = threading.Thread(target=self._loop, name="arm_tick", daemon=True)
        self._thread.start()
        self.event("start", f"supervisor started, {'sim' if self.adapter.is_sim else 'REAL ARM'}, q_start={np.round(q, 4).tolist()}")

    def stop(self, soft: bool = False) -> None:
        """Stop the tick loop and disable the motors.

        soft=True: first ramp the hold gains to zero over ``soft_landing_s`` (the arm
        sinks onto its support under gravity compensation), then ``settle_s`` of zero
        torque, read the resting pose, and only then switch the motors off. Use it
        from the park pose; from an unsupported pose the arm still ends on the floor.
        """
        if soft and self.q is not None:
            try:
                self._soft_landing()
            except Exception as e:
                self.error(f"soft landing failed: {e}")
        self.event("stop", "stopping: closing robot (motors off)")
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if soft and not self.adapter.is_sim and self.q is not None:
            try:
                self.adapter.robot.enter_zero_torque_idle()   # support carries the arm now
                time.sleep(self.settle_s)
                self.rest_pose = self.adapter.read_q()
                self.event("rest_pose", f"resting pose after soft landing: {np.round(self.rest_pose, 4).tolist()}")
            except Exception as e:
                self.error(f"reading the resting pose failed: {e}")
        try:
            self.adapter.close()
        finally:
            with self._lock:
                self.mode = IdleMode()
                self.mode_label = "idle"
            self._state_f.close()
            self._events_f.close()

    def _soft_landing(self) -> None:
        """Ramp the arm joints' PD gains to zero while the tick loop keeps holding."""
        with self._lock:
            q = self.q_sent if self.q_sent is not None else self.q
            self._enter_hold(q, reason="soft landing")
        self.event("soft_landing", f"ramping hold gains to zero over {self.soft_landing_s:.1f} s")
        n = max(1, int(self.soft_landing_s * self.rate))
        robot = self.adapter.robot
        if self.adapter.is_sim:
            # SimRobot has no PD gains; gravity-comp physics is the closest stand-in.
            self.adapter.enter_float()
            with self._lock:
                self._set_mode(FloatMode(), "float", self.q)
            time.sleep(self.soft_landing_s)
            return
        # Measured on the real YAM (2026-11-22): ramping only kp/kd changes nothing, because
        # i2rt's gravity feedforward slightly over-compensates at the park pose and lifts the
        # arm ~1 deg off its support. The feedforward is what has to fade, so the support takes
        # the load gradually; the PD gains fade with it and some damping stays until the end.
        kp0 = np.asarray(robot._kp, float).copy()
        kd0 = np.asarray(robot._kd, float).copy()
        g0 = np.asarray(robot.gravity_comp_factor, float).copy()
        for i in range(1, n + 1):
            alpha = 1.0 - i / n
            kp = kp0.copy()
            kd = kd0.copy()
            g = g0.copy()
            kp[:N_ARM] *= alpha
            kd[:N_ARM] *= max(alpha, 0.3)        # keep damping while the arm sinks
            g[:N_ARM] *= alpha
            robot.gravity_comp_factor = g      # applied by i2rt's loop every cycle
            robot.update_kp_kd(kp, kd)         # the hold tick re-sends the target with the new gains
            time.sleep(self.dt)
        kp = kp0.copy()
        kd = kd0.copy()
        g = g0.copy()
        kp[:N_ARM] = 0.0
        kd[:N_ARM] = 0.0
        g[:N_ARM] = 0.0
        robot.gravity_comp_factor = g
        robot.update_kp_kd(kp, kd)
        time.sleep(self.dt * 2)

    # ---------------------------------------------------------------- authority

    def unlock(self, name: str, source: str) -> tuple[bool, str]:
        if source != "ui":
            self.event("refused", f"unlock {name} from {source}", source=source)
            return False, "unlocking is only possible from the operator UI"
        if name not in MODES:
            return False, f"unknown mode {name}"
        with self._lock:
            self.unlocked.add(name)
        self.event("unlock", name, source=source)
        return True, f"{name} unlocked"

    def lock(self, name: str, source: str) -> tuple[bool, str]:
        if source != "ui":
            return False, "locking is only possible from the operator UI"
        with self._lock:
            if name in ALWAYS_ALLOWED:
                return False, f"{name} is always allowed"
            self.unlocked.discard(name)
            if self.mode_label == name:
                self._enter_hold(self.q, reason=f"{name} locked while active")
        self.event("lock", name, source=source)
        return True, f"{name} locked"

    # ---------------------------------------------------------------- mode changes

    def request_mode(self, name: str, source: str) -> tuple[bool, str]:
        if name not in MODES:
            return False, f"unknown mode {name}; one of {MODES}"
        with self._lock:
            if name not in self.unlocked:
                self.event("refused", f"mode {name} not unlocked", source=source)
                return False, f"mode {name} is not unlocked (operator UI only)"
            if self.q is None:
                return False, "no joint state yet"
            q = self.q.copy()
            try:
                if name == "hold":
                    self._enter_hold(q, reason=f"requested by {source}")
                elif name == "float":
                    self.adapter.enter_float()
                    self._set_mode(FloatMode(), "float", q)
                elif name == "scripted":
                    if self.pending_traj is None:
                        return False, "no trajectory loaded (arm_client load <file>)"
                    self._leave_float_if_needed(q)
                    self._set_mode(ScriptedMode(self.pending_traj), "scripted", q)
                elif name == "active":
                    self._leave_float_if_needed(q)
                    self._set_mode(ActiveMode(self.watchdog_s, self.active_grace_s), "active", q)
                elif name == "park":
                    self._leave_float_if_needed(q)
                    self._set_mode(ScriptedMode(self._park_trajectory()), "park", q)
            except Exception as e:  # never leave the loop without a valid mode
                self._enter_hold(q, reason=f"error entering {name}: {e}")
                self.error(f"entering {name} failed: {e}")
                return False, f"entering {name} failed: {e}"
        self.event("mode", f"{name}", source=source)
        return True, f"mode {name}"

    def _leave_float_if_needed(self, q: np.ndarray) -> None:
        if not self.mode.holds_pose and self.mode_label != "idle":
            self.adapter.leave_float(q)
            self.q_sent = q.copy()

    def _enter_hold(self, q: np.ndarray, reason: str) -> None:
        with self._lock:
            self._leave_float_if_needed(q)
            self._set_mode(HoldMode(), "hold", q)
        self.event("mode", f"hold ({reason})")

    def _set_mode(self, mode: Mode, label: str, q: np.ndarray) -> None:
        mode.enter(q)
        self.mode = mode
        self.mode_label = label

    def _park_trajectory(self) -> Trajectory:
        if self.park_pose_cfg is not None:
            pose = np.asarray(self.park_pose_cfg, float)
        else:
            pose = np.asarray(self.q_start, float)[:N_ARM]
        return Trajectory(name="park", waypoints=[(pose[:N_ARM], self.park_move_s)], relative=False)

    # ---------------------------------------------------------------- trajectories

    def load_trajectory(self, path: str, source: str) -> tuple[bool, str]:
        p = Path(path)
        if not p.is_absolute():
            p = self.repo_root / p
        try:
            traj = Trajectory.load(p)
        except Exception as e:
            return False, f"cannot load {p}: {e}"
        with self._lock:
            self.pending_traj = traj
        self.event("load", f"trajectory {traj.name} ({len(traj.waypoints)} waypoints, {traj.total_s():.1f}s) from {p}", source=source)
        return True, f"loaded {traj.name}: {len(traj.waypoints)} waypoints, {traj.total_s():.1f} s"

    def preview(self, path: str | None, source: str) -> dict[str, Any]:
        """Run a trajectory through the safety filter from the current pose without sending anything."""
        if path is not None:
            ok, msg = self.load_trajectory(path, source)
            if not ok:
                return {"ok": False, "msg": msg}
        with self._lock:
            traj = self.pending_traj
            q0 = None if self.q is None else self.q.copy()
        if traj is None or q0 is None:
            return {"ok": False, "msg": "no trajectory loaded or no joint state"}
        n = int(np.ceil(traj.total_s() / self.dt)) + 1
        q_prev = q0.copy()
        counts: dict[str, int] = {}
        margins = np.full(N_ARM, np.inf)
        ee_lo = np.full(3, np.inf)
        ee_hi = np.full(3, -np.inf)
        max_vel = 0.0
        for i in range(n):
            target = q0.copy()
            target[:N_ARM] = traj.sample(q0, i * self.dt)
            res = self.safety.apply(q_prev, target, self.dt)
            for ev in res.events:
                counts[ev] = counts.get(ev, 0) + 1
            margins = np.minimum(margins, np.minimum(res.q_safe[:N_ARM] - self.safety.limits.joint_lo, self.safety.limits.joint_hi - res.q_safe[:N_ARM]))
            if res.ee_pos is not None:
                ee_lo = np.minimum(ee_lo, res.ee_pos)
                ee_hi = np.maximum(ee_hi, res.ee_pos)
            max_vel = max(max_vel, float(np.abs(res.q_safe[:N_ARM] - q_prev[:N_ARM]).max() / self.dt))
            q_prev = res.q_safe
        report = {
            "ok": True,
            "trajectory": traj.name,
            "total_s": traj.total_s(),
            "ticks": n,
            "safety_interventions": counts,
            "min_joint_margin_rad": float(margins.min()),
            "peak_joint_vel_rad_s": max_vel,
            "ee_min_m": ee_lo.round(3).tolist(),
            "ee_max_m": ee_hi.round(3).tolist(),
            "clean": not counts,
        }
        self.event("preview", json.dumps(report), source=source)
        with self._lock:
            self.last_preview = report
        return report

    def set_active_velocity(self, qdot: list[float], source: str) -> tuple[bool, str]:
        with self._lock:
            if self.mode_label != "active" or not isinstance(self.mode, ActiveMode):
                return False, "not in active mode"
            try:
                self.mode.set_velocity(np.asarray(qdot, float))
            except ValueError as e:
                return False, str(e)
        return True, "ok"

    # ---------------------------------------------------------------- tick loop

    def _loop(self) -> None:
        next_t = time.monotonic()
        last = next_t
        rate_win: deque[float] = deque(maxlen=50)
        while not self._stop.is_set():
            now = time.monotonic()
            self.tick_jitter_ms = (now - next_t) * 1e3
            dt = now - last
            last = now
            rate_win.append(now)
            if len(rate_win) > 1:
                self.actual_rate = (len(rate_win) - 1) / (rate_win[-1] - rate_win[0])
            self._tick(dt if 0 < dt < 0.5 else self.dt)
            next_t += self.dt
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            elif sleep < -0.2:
                next_t = time.monotonic()

    def _tick(self, dt: float) -> None:
        try:
            q = self.adapter.read_q()
            self.read_failures = 0
        except Exception as e:
            self.read_failures += 1
            if self.read_failures >= self.read_fail_limit:
                self.error(f"joint read failed {self.read_failures}x: {e}")
            return
        with self._lock:
            self.q = q
            mode = self.mode
            label = self.mode_label
            target = mode.tick(q, dt)
            res = None
            if isinstance(mode, ActiveMode) and mode.starved():
                self._enter_hold(q, reason="active watchdog: no command")
                target = None
            if target is not None:
                ref = self.q_sent if (mode.holds_pose and self.q_sent is not None) else q
                res = self.safety.apply(ref, target, dt)
                self.adapter.command(res.q_safe)
                self.q_sent = res.q_safe.copy()
                self.ee_pos = res.ee_pos
                self.last_safety = res.events
                for ev in res.events:
                    self.safety_counts[ev] = self.safety_counts.get(ev, 0) + 1
                if isinstance(mode, ActiveMode):
                    mode.resync(res.q_safe)
            else:
                self.ee_pos = self.fk.site_pos(q)
                self.last_safety = []
            try:
                pb, Rb = self.fk.body_pose(q, self.camera_body)
                self.cam_pose = compose(pb, Rb, self.t_body_cam, self.R_body_cam)
            except Exception:
                self.cam_pose = None
            if mode.done():
                self._enter_hold(self.q_sent if self.q_sent is not None else q, reason=f"{label} finished")
            self.tick_count += 1
            rec = {
                "t": jetson_stamp(),
                "host_ts_ns": time.time_ns(),
                "tick": self.tick_count,
                "mode": label,
                "q": q.round(5).tolist(),
                "q_cmd": None if res is None else res.q_safe.round(5).tolist(),
                "ee": None if self.ee_pos is None else self.ee_pos.round(4).tolist(),
                "cam_pos": None if self.cam_pose is None else self.cam_pose[0].round(5).tolist(),
                "cam_quat_xyzw": None if self.cam_pose is None else matrix_to_quat_xyzw(self.cam_pose[1]).round(6).tolist(),
                "safety": self.last_safety,
            }
            self._state_f.write(json.dumps(rec) + "\n")
            if self.rerun is not None:
                try:
                    self.rerun.log_tick(rec["host_ts_ns"], q, None if res is None else res.q_safe, label, self.ee_pos, self.cam_pose, self.last_safety)
                except Exception as e:  # never let the viewer break the loop
                    if self.tick_count % 500 == 1:
                        self.error(f"rerun logging failed: {e}")
            if self.tick_count % int(self.rate) == 0:
                self._state_f.flush()

    # ---------------------------------------------------------------- status

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "sim": self.adapter.is_sim,
                "mode": self.mode_label,
                "mode_status": self.mode.status(),
                "unlocked": sorted(self.unlocked),
                "q": None if self.q is None else self.q.round(4).tolist(),
                "q_cmd": None if self.q_sent is None else self.q_sent.round(4).tolist(),
                "ee_pos": None if self.ee_pos is None else self.ee_pos.round(4).tolist(),
                "safety_last": list(self.last_safety),
                "safety_counts": dict(self.safety_counts),
                "pending_trajectory": None if self.pending_traj is None else self.pending_traj.name,
                "last_preview": self.last_preview,
                "cam_pos": None if self.cam_pose is None else self.cam_pose[0].round(4).tolist(),
                "cam_quat_xyzw": None if self.cam_pose is None else matrix_to_quat_xyzw(self.cam_pose[1]).round(6).tolist(),
                "rerun_uri": None if self.rerun is None else self.rerun.uri,
                "recording_id": None if self.rerun is None else self.rerun.recording_id,
                "tick": self.tick_count,
                "rate_hz": round(self.actual_rate, 1),
                "jitter_ms": round(self.tick_jitter_ms, 2),
                "read_failures": self.read_failures,
                "errors": list(self.errors)[-5:],
                "events": [f"{e['t'][11:23]} {e['kind']}: {e['msg']}" for e in list(self.events)[-8:]],
                "session_dir": str(self.session_dir),
            }

    # ---------------------------------------------------------------- command socket

    def handle_command(self, cmd: dict[str, Any], source: str = "client") -> dict[str, Any]:
        c = str(cmd.get("cmd", ""))
        if c == "status":
            return {"ok": True, **self.status()}
        if c == "set_mode":
            ok, msg = self.request_mode(str(cmd.get("mode", "")), source)
            return {"ok": ok, "msg": msg}
        if c == "load":
            ok, msg = self.load_trajectory(str(cmd.get("path", "")), source)
            return {"ok": ok, "msg": msg}
        if c == "preview":
            return self.preview(cmd.get("path"), source)
        if c == "velocity":
            ok, msg = self.set_active_velocity(list(cmd.get("qdot", [])), source)
            return {"ok": ok, "msg": msg}
        if c in ("unlock", "lock"):
            ok, msg = (self.unlock if c == "unlock" else self.lock)(str(cmd.get("mode", "")), source)
            return {"ok": ok, "msg": msg}
        return {"ok": False, "msg": f"unknown command {c!r}"}


class CommandServer:
    """Line-delimited JSON over a Unix socket; one request, one reply per line."""

    def __init__(self, sup: ArmSupervisor, path: Path) -> None:
        self.sup = sup
        self.path = path
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(str(self.path))
        os.chmod(self.path, 0o600)
        s.listen(8)
        s.settimeout(0.5)
        self._sock = s
        self._thread = threading.Thread(target=self._serve, name="arm_cmd_server", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            self._sock.close()
        if self.path.exists():
            self.path.unlink()

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn: socket.socket) -> None:
        with conn, conn.makefile("rwb") as f:
            for line in f:
                try:
                    req = json.loads(line.decode("utf-8"))
                    rep = self.sup.handle_command(req, source=str(req.get("source", "client")))
                except Exception as e:
                    rep = {"ok": False, "msg": f"bad request: {e}"}
                f.write((json.dumps(rep) + "\n").encode("utf-8"))
                f.flush()


def send_command(path: Path, cmd: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(path))
        s.sendall((json.dumps(cmd) + "\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf.decode("utf-8") or "{}")
