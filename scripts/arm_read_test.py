#!/usr/bin/env python3
"""ARM SCRIPT: enables the YAM's motors and holds the current pose while reading joint angles.

*** THIS SCRIPT OPERATES THE ARM. ***  Constructing the i2rt robot object enables
all motors and starts a control loop that holds the pose at start. It commands
NO motion, but a bug or a wrong gravity model can move the arm. Run it only with
a person at the bench who can cut the arm's power, and pass --i-am-at-the-bench.

Reads joint angles for --seconds at --rate Hz, prints them, logs them to
data/arm_read_<timestamp>.jsonl, then disables the motors.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eih.arm import close_arm, open_arm, read_joint_state  # noqa: E402
from eih.config import data_dir, load_config  # noqa: E402


def jetson_stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--seconds", type=float, default=5.0, help="how long to read (s)")
    p.add_argument("--rate", type=float, default=10.0, help="read rate (Hz)")
    p.add_argument("--float", action="store_true", help="gravity-compensation mode instead of holding the pose")
    p.add_argument("--i-am-at-the-bench", action="store_true", help="REQUIRED: a person is at the bench and can cut power")
    args = p.parse_args()

    if not args.i_am_at_the_bench:
        print("Refusing: this script enables the arm's motors. Re-run with --i-am-at-the-bench "
              "only when someone at the bench can cut the arm's power.")
        return 2

    cfg = load_config(args.config)
    arm_cfg = cfg.get("arm", {})
    out = data_dir(cfg) / f"arm_read_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    mode = "gravity-comp (floating)" if args.float else "hold pose"
    print(f"[{jetson_stamp()}] enabling arm on {arm_cfg.get('can_channel')} in {mode} mode ...")
    robot = open_arm(arm_cfg, hold_pose=not args.float)
    try:
        q0 = read_joint_state(robot).q
        print(f"[{jetson_stamp()}] motors enabled; {len(q0)} dofs; start pose (rad): {np.array2string(q0, precision=4)}")
        n = max(1, int(args.seconds * args.rate))
        period = 1.0 / args.rate
        with out.open("w", encoding="utf-8") as f:
            for i in range(n):
                t0 = time.perf_counter()
                st = read_joint_state(robot)
                f.write(json.dumps({"jetson_time": jetson_stamp(), "host_ts_ns": st.host_ts_ns, "q": st.q.tolist()}) + "\n")
                if i % int(args.rate) == 0:
                    drift = st.q - q0
                    print(f"[{jetson_stamp()}] q={np.array2string(st.q, precision=4)}  max|drift|={np.abs(drift).max():.4f} rad")
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
        q1 = read_joint_state(robot).q
        print(f"[{jetson_stamp()}] done; total drift from start (rad): {np.array2string(q1 - q0, precision=4)}; log: {out}")
    finally:
        close_arm(robot)
        print(f"[{jetson_stamp()}] motors disabled")
    return 0


if __name__ == "__main__":
    sys.exit(main())
