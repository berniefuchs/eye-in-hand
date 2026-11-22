#!/usr/bin/env python3
"""Client for the arm supervisor's command socket (run/arm.sock).

    python scripts/arm_client.py status [--json]
    python scripts/arm_client.py mode hold|float|scripted|active|park
    python scripts/arm_client.py hold
    python scripts/arm_client.py load configs/trajectories/wiggle_j2.yaml
    python scripts/arm_client.py preview [configs/trajectories/wiggle_j2.yaml]
    python scripts/arm_client.py vel 0 0.1 0 0 0 0        # one velocity command (active mode)
    python scripts/arm_client.py watch [--seconds N]       # poll status

Modes can only be entered if the operator unlocked them in the supervisor UI.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eih.arm_supervisor import send_command  # noqa: E402
from eih.config import load_config  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm-config", default=str(REPO_ROOT / "configs" / "arm.yaml"))
    p.add_argument("--json", action="store_true", help="print raw JSON replies")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sp = sub.add_parser("mode"); sp.add_argument("name")
    sub.add_parser("hold")
    sp = sub.add_parser("load"); sp.add_argument("path")
    sp = sub.add_parser("preview"); sp.add_argument("path", nargs="?")
    sp = sub.add_parser("vel"); sp.add_argument("qdot", type=float, nargs=6)
    sp = sub.add_parser("watch"); sp.add_argument("--seconds", type=float, default=10.0); sp.add_argument("--period", type=float, default=0.5)
    args = p.parse_args()

    sup_cfg = load_config(args.arm_config)
    sock = REPO_ROOT / str(sup_cfg.get("supervisor", {}).get("socket", "run/arm.sock"))
    if not sock.exists():
        print(f"supervisor socket {sock} not found: is scripts/arm_supervisor.py running?")
        return 2

    def call(req: dict) -> dict:
        req["source"] = "client"
        rep = send_command(sock, req)
        if args.json:
            print(json.dumps(rep))
        return rep

    if args.cmd == "status":
        rep = call({"cmd": "status"})
        if not args.json:
            for k in ("sim", "mode", "mode_status", "unlocked", "q", "q_cmd", "ee_pos", "safety_last", "safety_counts", "pending_trajectory", "tick", "rate_hz", "jitter_ms", "read_failures", "errors", "session_dir"):
                print(f"{k:19s} {rep.get(k)}")
            for e in rep.get("events", []):
                print("  ", e)
        return 0
    if args.cmd in ("mode", "hold"):
        rep = call({"cmd": "set_mode", "mode": "hold" if args.cmd == "hold" else args.name})
    elif args.cmd == "load":
        rep = call({"cmd": "load", "path": args.path})
    elif args.cmd == "preview":
        rep = call({"cmd": "preview", "path": args.path})
        if not args.json:
            for k, v in rep.items():
                print(f"{k:24s} {v}")
        return 0 if rep.get("ok") else 1
    elif args.cmd == "vel":
        rep = call({"cmd": "velocity", "qdot": args.qdot})
    elif args.cmd == "watch":
        t0 = time.monotonic()
        while time.monotonic() - t0 < args.seconds:
            st = call({"cmd": "status"})
            if not args.json:
                print(f"{st.get('mode'):9s} q={st.get('q')} ee={st.get('ee_pos')} safety={st.get('safety_last')} {st.get('rate_hz')}Hz")
            time.sleep(args.period)
        return 0
    else:
        return 2
    if not args.json:
        print(("ok: " if rep.get("ok") else "REFUSED: ") + str(rep.get("msg")))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
