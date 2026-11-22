#!/usr/bin/env python3
"""Replay a recorded arm session (data/arm_<ts>/state.jsonl) in the MuJoCo viewer.

Plays the measured joint angles back at recorded speed on the simulated YAM
(laptop, WSLg window), prints mode changes as they come up, and ends with
per-mode statistics: hold error, peak joint velocity, safety interventions.
Nothing here talks to the real arm.

    python scripts/arm_replay.py data/arm_20261122_162754            # from the Jetson, after rsync
    python scripts/arm_replay.py data/arm_20261122_162754 --speed 2 --loop
    python scripts/arm_replay.py data/arm_20261122_162754 --no-viewer  # statistics only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eih.config import load_config  # noqa: E402


def load_session(session: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    state_f = session / "state.jsonl"
    if not state_f.exists():
        raise FileNotFoundError(f"{state_f} not found")
    states = [json.loads(l) for l in state_f.open(encoding="utf-8") if l.strip()]
    events_f = session / "events.jsonl"
    events = [json.loads(l) for l in events_f.open(encoding="utf-8") if l.strip()] if events_f.exists() else []
    return states, events


def stats(states: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-mode: ticks, duration, max/mean |q - q_cmd| (deg), peak joint velocity (rad/s), safety counts."""
    out: dict[str, dict[str, Any]] = {}
    prev_q: np.ndarray | None = None
    prev_t: int | None = None
    for r in states:
        m = r["mode"]
        d = out.setdefault(m, {"ticks": 0, "t0": r["host_ts_ns"], "t1": r["host_ts_ns"], "err": [], "vel": [], "safety": {}})
        d["ticks"] += 1
        d["t1"] = r["host_ts_ns"]
        q = np.asarray(r["q"], float)
        if r.get("q_cmd") is not None:
            d["err"].append(np.degrees(np.abs(q[:6] - np.asarray(r["q_cmd"], float)[:6])).max())
        if prev_q is not None and prev_t is not None and r["host_ts_ns"] > prev_t:
            dt = (r["host_ts_ns"] - prev_t) / 1e9
            if dt < 0.5:
                d["vel"].append(float(np.abs(q[:6] - prev_q[:6]).max() / dt))
        for ev in r.get("safety", []):
            d["safety"][ev] = d["safety"].get(ev, 0) + 1
        prev_q, prev_t = q, r["host_ts_ns"]
    for m, d in out.items():
        d["duration_s"] = round((d["t1"] - d["t0"]) / 1e9, 2)
        d["max_err_deg"] = round(float(max(d["err"])), 3) if d["err"] else None
        d["mean_err_deg"] = round(float(np.mean(d["err"])), 3) if d["err"] else None
        d["peak_vel_rad_s"] = round(max(d["vel"]), 3) if d["vel"] else None
        for k in ("t0", "t1", "err", "vel"):
            d.pop(k)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", help="session directory (contains state.jsonl)")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed factor")
    p.add_argument("--loop", action="store_true")
    p.add_argument("--no-viewer", action="store_true", help="only print statistics")
    p.add_argument("--config", default=None)
    args = p.parse_args()

    session = Path(args.session)
    if not session.is_absolute():
        session = REPO_ROOT / session
    states, events = load_session(session)
    print(f"session {session.name}: {len(states)} ticks, {len(events)} events, "
          f"{(states[-1]['host_ts_ns'] - states[0]['host_ts_ns']) / 1e9:.1f} s, modes: {sorted({r['mode'] for r in states})}")
    for e in events:
        if e["kind"] in ("start", "mode", "load", "error", "signal", "stop"):
            print(f"  {e['t'][11:23]} {e['kind']}: {e['msg'][:100]}")
    print("per-mode statistics:")
    for m, d in stats(states).items():
        print(f"  {m:9s} {d}")
    if args.no_viewer:
        return 0

    import mujoco.viewer
    from arm_supervisor import build_sim_robot

    cfg = load_config(args.config)
    robot = build_sim_robot(cfg.get("arm", {}), states[0]["q"])
    try:
        with mujoco.viewer.launch_passive(robot._model, robot._data) as v:
            while v.is_running():
                t_start = time.monotonic()
                ts0 = states[0]["host_ts_ns"]
                last_mode = None
                for r in states:
                    if not v.is_running():
                        break
                    due = t_start + (r["host_ts_ns"] - ts0) / 1e9 / args.speed
                    while time.monotonic() < due:
                        time.sleep(0.002)
                    if r["mode"] != last_mode:
                        print(f"  t={(r['host_ts_ns'] - ts0) / 1e9:7.2f}s  mode {r['mode']}")
                        last_mode = r["mode"]
                    robot.command_joint_pos(np.asarray(r["q"], float))
                    with robot._lock, v.lock():
                        v.sync()
                if not args.loop:
                    break
                print("  looping")
    finally:
        robot.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
