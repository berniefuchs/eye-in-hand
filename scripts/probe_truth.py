#!/usr/bin/env python3
"""Ground truth by probing: fingertip positions while the arm stood still in float mode.

The operator floats the arm, closes the gripper and touches the tag centre with the
fingertips (the model's grasp_site is the midpoint of the two tips' distal facets), holds
still for a few seconds and backs off. This script lists every stationary window inside the
float intervals of a session with the logged end-effector position, so the probed position
can be passed to eval_session.py --truth. No arm interface is imported here.

    python scripts/probe_truth.py data/arm_<session>                # all float windows
    python scripts/probe_truth.py data/arm_<session> --after 21:33  # only after this local time
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from eih.session import Session  # noqa: E402


def still_windows(rows: list[dict], min_s: float, tol_rad: float) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """(start_ns, end_ns, mean ee, joint spread) for runs of ticks whose joints stay within tol_rad."""
    out = []
    i = 0
    while i < len(rows):
        q0 = np.asarray(rows[i]["q"][:6], float)
        j = i
        while j + 1 < len(rows) and np.max(np.abs(np.asarray(rows[j + 1]["q"][:6], float) - q0)) < tol_rad:
            j += 1
        t0, t1 = int(rows[i]["host_ts_ns"]), int(rows[j]["host_ts_ns"])
        if (t1 - t0) / 1e9 >= min_s:
            ee = np.array([r["ee"] for r in rows[i:j + 1] if r.get("ee") is not None], float)
            qs = np.array([r["q"][:6] for r in rows[i:j + 1]], float)
            out.append((t0, t1, ee.mean(axis=0), qs.max(axis=0) - qs.min(axis=0)))
        i = j + 1
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session")
    p.add_argument("--after", default=None, help="local clock HH:MM[:SS]; ignore windows before this time")
    p.add_argument("--min-s", type=float, default=1.5, help="minimum stationary duration")
    p.add_argument("--tol", type=float, default=0.004, help="joint motion tolerance (rad) for 'stationary'")
    args = p.parse_args()

    s = Session.load(args.session if Path(args.session).is_absolute() else REPO_ROOT / args.session)
    after_ns = None
    if args.after:
        d = datetime.fromtimestamp(s.state[0]["host_ts_ns"] / 1e9)
        parts = [int(x) for x in args.after.split(":")] + [0, 0]
        after_ns = int(d.replace(hour=parts[0], minute=parts[1], second=parts[2], microsecond=0).timestamp() * 1e9)
    found = 0
    for mode, t0, t1 in s.mode_segments():
        if mode != "float" or (after_ns is not None and t1 < after_ns):
            continue
        rows = [r for r in s.state if t0 <= int(r["host_ts_ns"]) <= t1 and (after_ns is None or int(r["host_ts_ns"]) >= after_ns)]
        for a, b, ee, spread in still_windows(rows, args.min_s, args.tol):
            found += 1
            print(f"float {datetime.fromtimestamp(a / 1e9).strftime('%H:%M:%S')} - {datetime.fromtimestamp(b / 1e9).strftime('%H:%M:%S')} "
                  f"({(b - a) / 1e9:4.1f} s still)  fingertips (base frame) {ee.round(4).tolist()}  joint spread max {spread.max():.4f} rad")
    if not found:
        print("no stationary float windows found (is the arm in float, held still >= --min-s seconds?)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
