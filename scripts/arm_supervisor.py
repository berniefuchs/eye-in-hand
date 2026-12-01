#!/usr/bin/env python3
"""ARM SUPERVISOR: owns the YAM (real or simulated), runs modes, safety filter, logging, and the operator UI.

*** WITH --i-am-at-the-bench THIS SCRIPT ENABLES THE ARM'S MOTORS. *** The robot
object holds the pose from the moment it exists. Only run it on the real arm
with a person at the bench who can cut the arm's power.

    python scripts/arm_supervisor.py --sim --viewer          # laptop: MuJoCo window + UI
    python scripts/arm_supervisor.py --sim --no-ui --unlock float,scripted,active   # headless tests
    python scripts/arm_supervisor.py --i-am-at-the-bench     # Jetson: REAL ARM, UI in tmux

Keys in the UI:  h hold   f float   s scripted (needs a loaded trajectory)   a active   p park
                 SPACE = hold now      H/F/S/A/P = toggle unlock of that mode      q = quit (park, confirm, motors off)
Other scripts talk to it with scripts/arm_client.py over run/arm.sock; they can only enter unlocked modes.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eih.arm_supervisor import MODES, ArmSupervisor, CommandServer, RobotAdapter  # noqa: E402
from eih.config import load_config  # noqa: E402

KEY_MODE = {"h": "hold", "f": "float", "s": "scripted", "a": "active", "p": "park", " ": "hold"}
KEY_UNLOCK = {"H": "hold", "F": "float", "S": "scripted", "A": "active", "P": "park"}


def build_sim_robot(arm_cfg: dict[str, Any], start_pose: list[float] | None, joint_damping: float = 1.0) -> Any:
    """Simulated YAM with its physics thread running, teleported to start_pose (6 arm joints + gripper).

    i2rt's constructor does not start SimRobot's physics loop, so without ``start_server``
    float mode would simulate nothing. The model has no joint damping, so a pushed arm
    would swing forever; ``joint_damping`` (N m s/rad) stands in for the real joints' friction.
    """
    from i2rt.robots.get_robot import get_yam_robot
    from i2rt.robots.utils import ArmType, GripperType

    robot = get_yam_robot(
        channel="sim",
        arm_type=ArmType[str(arm_cfg.get("arm_type", "YAM"))],
        gripper_type=GripperType[str(arm_cfg.get("gripper_type", "LINEAR_4310"))],
        sim=True,
        zero_gravity_mode=False,
    )
    with robot._lock:
        robot._model.dof_damping[:6] = float(joint_damping)
    q = np.asarray(robot.get_joint_pos(), float).copy()
    if start_pose:
        n = min(len(start_pose), len(q))
        q[:n] = np.asarray(start_pose, float)[:n]
    robot.start_server()        # physics thread (grav-comp float); the next command pauses it
    robot.command_joint_pos(q)  # hold the start pose
    return robot


def build_robot(args: argparse.Namespace, arm_cfg: dict[str, Any], sup_cfg: dict[str, Any]) -> RobotAdapter:
    if args.sim:
        pose = sup_cfg.get("supervisor", {}).get("sim_start_pose")
        if args.sim_start_zero:
            pose = None
        if args.sim_start_pose:
            pose = list(args.sim_start_pose)
        damping = float(sup_cfg.get("supervisor", {}).get("sim_joint_damping", 1.0))
        return RobotAdapter(build_sim_robot(arm_cfg, pose, damping), is_sim=True)
    from eih.arm import open_arm

    return RobotAdapter(open_arm(arm_cfg, hold_pose=True), is_sim=False)


def viewer_thread(adapter: RobotAdapter, stop: threading.Event) -> None:
    import mujoco.viewer

    robot = adapter.robot
    model, data = robot._model, robot._data  # SimRobot internals
    phys_lock = getattr(robot, "_lock", None)  # SimRobot steps physics under this lock
    with mujoco.viewer.launch_passive(model, data) as v:
        while v.is_running() and not stop.is_set():
            if phys_lock is not None:
                with phys_lock, v.lock():
                    v.sync()
            else:
                with v.lock():
                    v.sync()
            time.sleep(1 / 60)


MODE_COLOR = {"hold": 1, "park": 1, "float": 2, "scripted": 2, "active": 3}   # curses pair ids
MODE_FOR_UNLOCK_KEY = {v: k for k, v in KEY_UNLOCK.items()}                   # mode -> uppercase key


def trajectory_files(traj_dir: Path) -> list[Path]:
    return sorted(traj_dir.glob("*.yaml"))[:9]


def preview_line(rep: dict[str, Any] | None) -> str:
    if not rep:
        return ""
    if not rep.get("ok"):
        return f"preview failed: {rep.get('msg')}"
    verdict = "CLEAN" if rep.get("clean") else f"NOT CLEAN {rep.get('safety_interventions')}"
    return (f"preview {rep.get('trajectory')}: {rep.get('total_s')} s, {verdict}, peak {rep.get('peak_joint_vel_rad_s', 0):.2f} rad/s, "
            f"joint margin {rep.get('min_joint_margin_rad', 0):.3f} rad, ee z {rep.get('ee_min_m', [0,0,0])[2]:.3f}..{rep.get('ee_max_m', [0,0,0])[2]:.3f} m")


class UiState:
    """Keyboard state machine of the operator UI (kept separate from curses so it is testable)."""

    def __init__(self, sup: Any, traj_dir: Path, stop: threading.Event) -> None:
        self.sup = sup
        self.traj_dir = traj_dir
        self.stop = stop
        self.prompt = ""          # highlighted question awaiting a key
        self.pending: tuple[str, str] | None = None   # (kind, arg): "unlock_enter"/"quit"/"pick"
        self.msg = ""             # last result / reason line
        self.msg_bad = False
        self.files: list[Path] = []
        self.quit_after_park = False

    def say(self, text: str, bad: bool = False) -> None:
        self.msg, self.msg_bad = text, bad

    def key(self, k: str) -> None:
        if self.pending is not None:
            kind, arg = self.pending
            self.pending, self.prompt = None, ""
            if kind == "unlock_enter":
                if k == MODE_FOR_UNLOCK_KEY[arg]:
                    self.sup.unlock(arg, "ui")
                    ok, m = self.sup.request_mode(arg, "ui")
                    self.say(f"{arg} unlocked and entered" if ok else m, not ok)
                else:
                    self.say(f"cancelled; {arg} stays locked")
            elif kind == "quit":
                if k == "y":
                    self.stop.set()
                elif k == "p":
                    self.sup.unlock("park", "ui")
                    ok, m = self.sup.request_mode("park", "ui")
                    if ok:
                        self.quit_after_park = True
                        self.sup.soft_stop_requested = True
                        self.say("parking; then the hold gains ramp down (soft landing) and the motors go off")
                    else:
                        self.say(m, True)
                elif k == "s":
                    self.sup.soft_stop_requested = True
                    self.stop.set()
                else:
                    self.say("quit cancelled")
            elif kind == "pick":
                if k.isdigit() and 1 <= int(k) <= len(self.files):
                    f = self.files[int(k) - 1]
                    ok, m = self.sup.load_trajectory(str(f), "ui")
                    if ok:
                        rep = self.sup.preview(None, "ui")
                        self.say(preview_line(rep), not rep.get("clean", False))
                    else:
                        self.say(m, True)
                else:
                    self.say("no trajectory picked")
            return
        if k == "q":
            self.pending, self.prompt = ("quit", ""), "QUIT: p = park, soft landing, motors off   s = soft landing HERE, motors off   y = motors off HERE now   other = cancel"
        elif k == "l":
            self.files = trajectory_files(self.traj_dir)
            if not self.files:
                self.say(f"no trajectories in {self.traj_dir}", True)
            else:
                self.pending = ("pick", "")
                self.prompt = "LOAD: " + "  ".join(f"{i + 1}={f.stem}" for i, f in enumerate(self.files)) + "   other = cancel"
        elif k in KEY_UNLOCK:
            m = KEY_UNLOCK[k]
            if m in self.sup.unlocked and m != "hold":
                self.sup.lock(m, "ui"); self.say(f"{m} locked")
            else:
                self.sup.unlock(m, "ui"); self.say(f"{m} unlocked")
        elif k in KEY_MODE:
            m = KEY_MODE[k]
            if m not in self.sup.unlocked:
                self.pending = ("unlock_enter", m)
                self.prompt = f"{m} is locked.  Press {MODE_FOR_UNLOCK_KEY[m]} to unlock and enter, any other key to cancel"
                return
            if m == "scripted" and self.sup.status().get("pending_trajectory") is None:
                self.say("scripted needs a trajectory: press l to pick one", True)
                return
            ok, msg = self.sup.request_mode(m, "ui")
            self.say(msg if ok else msg, not ok)

    def tick(self, st: dict[str, Any]) -> None:
        if self.quit_after_park and st.get("mode") == "hold" and any("park finished" in e for e in st.get("events", [])):
            self.stop.set()


def ui_loop(stdscr: Any, sup: ArmSupervisor, refresh_hz: float, stop: threading.Event, traj_dir: Path | None = None) -> None:
    import curses

    curses.curs_set(0)
    stdscr.nodelay(True)
    have_color = False
    try:
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_GREEN, -1)
        curses.init_pair(2, curses.COLOR_YELLOW, -1)
        curses.init_pair(3, curses.COLOR_RED, -1)
        curses.init_pair(4, curses.COLOR_BLACK, curses.COLOR_YELLOW)
        curses.init_pair(5, curses.COLOR_WHITE, curses.COLOR_RED)
        have_color = True
    except Exception:
        pass

    def attr(pair: int, bold: bool = False) -> int:
        a = curses.color_pair(pair) if have_color else 0
        return a | (curses.A_BOLD if bold else 0)

    ui = UiState(sup, traj_dir or getattr(sup, "scripted_dir", Path("configs/trajectories")), stop)
    period = 1.0 / refresh_hz
    while not stop.is_set():
        ch = stdscr.getch()
        if ch != -1 and 0 <= ch < 256:
            ui.key(chr(ch))
        st = sup.status()
        ui.tick(st)
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        row = [0]

        def put(text: str, a: int = 0) -> None:
            if row[0] < h - 1:
                try:
                    stdscr.addstr(row[0], 0, text[: w - 1], a)
                except curses.error:
                    pass
            row[0] += 1

        mode = st["mode"]
        put("ARM SUPERVISOR  " + ("[SIMULATION]" if st["sim"] else "[REAL ARM - motors live]"), attr(3 if not st["sim"] else 1, True))
        put(f"mode: {mode.upper():<9} {st['mode_status']}", attr(MODE_COLOR.get(mode, 0), True))
        put("unlocked: " + "  ".join(f"[{m}]" if m in st["unlocked"] else f" {m} " for m in MODES))
        q = st["q"] or []
        qc = st["q_cmd"] or []
        put("q   (deg): " + " ".join(f"{np.degrees(v):7.2f}" for v in q[:6]) + (f"   grip {q[6]:.3f}" if len(q) > 6 else ""))
        put("cmd (deg): " + " ".join(f"{np.degrees(v):7.2f}" for v in qc[:6]))
        if q and qc:
            err = [np.degrees(a - b) for a, b in zip(q[:6], qc[:6])]
            put("err (deg): " + " ".join(f"{e:7.2f}" for e in err) + f"   max |err| {max(abs(e) for e in err):.2f}")
        safety_now = st["safety_last"]
        put(f"ee (m): {st['ee_pos']}   safety now: {safety_now}   counts: {st['safety_counts']}", attr(5, True) if safety_now else 0)
        put(f"tick {st['tick']}  {st['rate_hz']} Hz  jitter {st['jitter_ms']} ms  read_fail {st['read_failures']}  traj: {st['pending_trajectory']}")
        pv = preview_line(st.get("last_preview"))
        if pv:
            put(pv, attr(1 if st["last_preview"].get("clean") else 2))
        put(f"log: {st['session_dir']}")
        put("")
        if ui.prompt:
            put(ui.prompt, attr(4, True))
        elif ui.msg:
            put(ui.msg, attr(3 if ui.msg_bad else 1, True))
        else:
            put("")
        put("keys: h hold  f float  s scripted  a active  p park  SPACE hold  l load trajectory  H/F/S/A/P lock/unlock  q quit")
        put("")
        put("events:")
        for e in st["events"]:
            put("  " + e)
        if st["errors"]:
            put("errors:", attr(3, True))
            for e in st["errors"]:
                put("  " + e, attr(3))
        stdscr.refresh()
        time.sleep(period)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", action="store_true", help="simulated YAM (MuJoCo) instead of the real arm")
    p.add_argument("--viewer", action="store_true", help="(sim) open the MuJoCo viewer window")
    p.add_argument("--no-ui", action="store_true", help="no terminal UI (headless; control via arm_client)")
    p.add_argument("--unlock", default="", help="(sim only) comma-separated modes to unlock at start")
    p.add_argument("--i-am-at-the-bench", action="store_true", help="REQUIRED for the real arm")
    p.add_argument("--config", default=None, help="main config (arm.can_channel, types)")
    p.add_argument("--arm-config", default=str(REPO_ROOT / "configs" / "arm.yaml"))
    p.add_argument("--max-seconds", type=float, default=0.0, help="(headless) stop after this many seconds")
    p.add_argument("--sim-start-zero", action="store_true", help="(sim) start at all-zero joints instead of supervisor.sim_start_pose")
    p.add_argument("--sim-start-pose", type=float, nargs="+", default=None, help="(sim) start pose, 6 or 7 joint values (rad)")
    p.add_argument("--rerun", action="store_true", help="serve a rerun viewer (3D arm, joint plots; camera_stream joins it)")
    args = p.parse_args()

    if not args.sim and not args.i_am_at_the_bench:
        print("Refusing: without --sim this enables the REAL arm. Re-run with --i-am-at-the-bench only with a person at the bench.")
        return 2
    if args.unlock and not args.sim:
        print("Refusing: --unlock is only allowed in simulation; on the real arm unlock modes in the UI.")
        return 2
    if args.viewer and not args.sim:
        print("Refusing: --viewer is for simulation only.")
        return 2
    if args.viewer and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("Refusing: --viewer needs a display (DISPLAY/WAYLAND_DISPLAY unset). The MuJoCo window opens on the "
              "laptop in WSL, not over SSH on the Jetson; see ARM.md. Run without --viewer for the terminal UI only.")
        return 2

    cfg = load_config(args.config)
    arm_cfg = cfg.get("arm", {})
    sup_cfg = load_config(args.arm_config)

    adapter = build_robot(args, arm_cfg, sup_cfg)
    sup = ArmSupervisor(sup_cfg, adapter, REPO_ROOT)
    server = CommandServer(sup, REPO_ROOT / str(sup_cfg.get("supervisor", {}).get("socket", "run/arm.sock")))
    stop = threading.Event()

    import signal

    def _on_signal(signum: int, _frame: Any) -> None:
        sup.event("signal", f"received signal {signum}; shutting down")
        stop.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    try:
        if args.rerun:
            from eih.rerun_arm import ArmRerunLogger

            rcfg = sup_cfg.get("rerun", {})
            logger = ArmRerunLogger(sup.fk, sup.camera_body, sup_cfg.get("camera", {}).get("intrinsics"),
                                    twin_rate_hz=float(rcfg.get("twin_rate_hz", 20.0)), meshes=bool(rcfg.get("meshes", True)))
            uri = logger.serve(int(rcfg.get("grpc_port", 9876)), int(rcfg.get("web_port", 9090)), str(rcfg.get("server_memory_limit", "64MB")))
            sup.rerun = logger
            import urllib.parse

            if getattr(logger, "joined", False):
                print(f"[rerun] joined the viewer already served on this machine (e.g. by camera_stream) at {uri}; "
                      f"the arm twin appears as a second recording in the viewer's recordings list")
            print(f"[rerun] native viewer (recommended on the laptop):  .venv/bin/rerun --connect {uri}")
            print(f"[rerun] browser (forward ports {rcfg.get('web_port', 9090)} and {rcfg.get('grpc_port', 9876)} over SSH): "
                  f"http://localhost:{rcfg.get('web_port', 9090)}/?url={urllib.parse.quote(uri, safe='')}")
        sup.start()
        server.start()
        for m in [m for m in args.unlock.split(",") if m]:
            sup.unlock(m, "ui")
        print(f"[supervisor] session log: {sup.session_dir}; socket: {server.path}")
        if args.viewer:
            threading.Thread(target=viewer_thread, args=(adapter, stop), name="viewer", daemon=True).start()
        if args.no_ui:
            t0 = time.monotonic()
            while not stop.is_set():
                time.sleep(0.2)
                if args.max_seconds and time.monotonic() - t0 > args.max_seconds:
                    break
        else:
            import curses

            curses.wrapper(ui_loop, sup, float(sup_cfg.get("ui", {}).get("refresh_hz", 10)), stop)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.stop()
        sup.stop(soft=getattr(sup, "soft_stop_requested", False))
        if getattr(sup, "rest_pose", None) is not None:
            print(f"[supervisor] resting pose after soft landing: {np.round(sup.rest_pose, 4).tolist()}")
        print(f"[supervisor] stopped; log in {sup.session_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
