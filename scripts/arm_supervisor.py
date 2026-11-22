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


def build_robot(args: argparse.Namespace, arm_cfg: dict[str, Any]) -> RobotAdapter:
    if args.sim:
        from i2rt.robots.get_robot import get_yam_robot
        from i2rt.robots.utils import ArmType, GripperType

        robot = get_yam_robot(
            channel="sim",
            arm_type=ArmType[str(arm_cfg.get("arm_type", "YAM"))],
            gripper_type=GripperType[str(arm_cfg.get("gripper_type", "LINEAR_4310"))],
            sim=True,
            zero_gravity_mode=False,
        )
        return RobotAdapter(robot, is_sim=True)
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


def ui_loop(stdscr: Any, sup: ArmSupervisor, refresh_hz: float, stop: threading.Event) -> None:
    import curses

    curses.curs_set(0)
    stdscr.nodelay(True)
    period = 1.0 / refresh_hz
    confirm_quit = False
    while not stop.is_set():
        ch = stdscr.getch()
        if ch != -1:
            k = chr(ch) if 0 <= ch < 256 else ""
            if confirm_quit:
                if k == "y":
                    stop.set()
                    break
                confirm_quit = False
            elif k == "q":
                confirm_quit = True
            elif k in KEY_UNLOCK:
                m = KEY_UNLOCK[k]
                if m in sup.unlocked and m != "hold":
                    sup.lock(m, "ui")
                else:
                    sup.unlock(m, "ui")
            elif k in KEY_MODE:
                sup.request_mode(KEY_MODE[k], "ui")
        st = sup.status()
        stdscr.erase()
        rows = []
        title = "ARM SUPERVISOR  " + ("[SIMULATION]" if st["sim"] else "[REAL ARM - motors live]")
        rows.append(title)
        rows.append(f"mode: {st['mode']:<9} {st['mode_status']}")
        rows.append("unlocked: " + "  ".join(f"[{m}]" if m in st["unlocked"] else f" {m} " for m in MODES))
        q = st["q"] or []
        rows.append("q   (deg): " + " ".join(f"{np.degrees(v):7.2f}" for v in q[:6]) + (f"   grip {q[6]:.3f}" if len(q) > 6 else ""))
        qc = st["q_cmd"] or []
        rows.append("cmd (deg): " + " ".join(f"{np.degrees(v):7.2f}" for v in qc[:6]))
        ee = st["ee_pos"]
        rows.append(f"ee (m): {ee}   safety now: {st['safety_last']}   counts: {st['safety_counts']}")
        rows.append(f"tick {st['tick']}  {st['rate_hz']} Hz  jitter {st['jitter_ms']} ms  read_fail {st['read_failures']}  traj: {st['pending_trajectory']}")
        rows.append(f"log: {st['session_dir']}")
        rows.append("")
        rows.append("keys: h hold  f float  s scripted  a active  p park  SPACE hold  H/F/S/A/P toggle unlock  q quit")
        if confirm_quit:
            rows.append(">>> quit: park is NOT automatic. Press y to disable motors now, any other key to cancel <<<")
        rows.append("")
        rows.append("events:")
        rows += ["  " + e for e in st["events"]]
        if st["errors"]:
            rows.append("errors:")
            rows += ["  " + e for e in st["errors"]]
        h, w = stdscr.getmaxyx()
        for i, r in enumerate(rows[: h - 1]):
            try:
                stdscr.addstr(i, 0, r[: w - 1])
            except curses.error:
                pass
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

    cfg = load_config(args.config)
    arm_cfg = cfg.get("arm", {})
    sup_cfg = load_config(args.arm_config)

    adapter = build_robot(args, arm_cfg)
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
        sup.stop()
        print(f"[supervisor] stopped; log in {sup.session_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
