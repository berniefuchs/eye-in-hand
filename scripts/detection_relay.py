#!/usr/bin/env python3
"""Fan out camera detections to several consumers. Never commands the arm.

camera_stream.py sends each frame's record as one datagram to run/cam.sock.d,
which only one process can bind. This relay binds it and re-sends every datagram
to the given output sockets, so the live estimator and the gaze controller can
listen at the same time:

    python scripts/detection_relay.py &
    python scripts/live_estimator.py --source camera --socket run/cam_est.sock ...
    python scripts/gaze_controller.py --source camera --socket run/cam_gaze.sock ...
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-socket", default=str(REPO_ROOT / "run" / "cam.sock"), help="socket camera_stream publishes on (its .d is bound)")
    p.add_argument("--out", nargs="+", default=[str(REPO_ROOT / "run" / "cam_est.sock"), str(REPO_ROOT / "run" / "cam_gaze.sock")],
                   help="sockets to forward to (each one's .d is the send target)")
    p.add_argument("--print-every", type=int, default=1000)
    args = p.parse_args()

    in_path = args.in_socket + ".d"
    try:
        os.unlink(in_path)
    except FileNotFoundError:
        pass
    rx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    rx.bind(in_path)
    tx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    outs = [o + ".d" for o in args.out]
    print(f"relaying {in_path} -> {outs}", flush=True)
    n = 0
    while True:
        data = rx.recv(1 << 16)
        n += 1
        for o in outs:
            try:
                tx.sendto(data, o)
            except OSError:
                pass  # consumer not (yet) listening: drop, like the original single socket
        if args.print_every and n % args.print_every == 0:
            print(f"relayed {n} datagrams", flush=True)


if __name__ == "__main__":
    sys.exit(main())
