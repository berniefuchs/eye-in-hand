#!/usr/bin/env python3
"""ACTIVE-MODE CLIENT: drives the arm supervisor's active mode with the gaze controller.

*** THIS SCRIPT COMMANDS ARM MOTION (through the supervisor's active mode). *** The
operator must have unlocked active mode (key A) and a person must be at the bench.
Velocities go through the supervisor's safety filter and watchdog; stop sending
and the supervisor returns to hold within watchdog_s.

Detections come from scripts/camera_stream.py (--source camera, Unix datagram
socket run/cam.sock.d) or, for simulation, from a synthetic tag projected through
the supervisor's live camera pose (--source sim-tag).

    python scripts/gaze_controller.py --source sim-tag --duration 12     # against arm_supervisor.py --sim
    python scripts/gaze_controller.py --source camera --duration 20      # real arm + camera stream, person at the bench
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eih.tags import quad_centre  # noqa: E402
from eih.arm_safety import ForwardKinematics  # noqa: E402
from eih.arm_supervisor import send_command  # noqa: E402
from eih.camera import Intrinsics  # noqa: E402
from eih.config import load_config  # noqa: E402
from eih.frames import quat_wxyz_to_matrix, rpy_to_matrix  # noqa: E402
from eih.gaze import CameraJacobian, GazeController, GazeGains  # noqa: E402
from eih.sim_camera import SyntheticCamera, Tag  # noqa: E402


class LiveDetections:
    """Latest tag pixel from the camera stream's datagram socket."""

    def __init__(self, path: Path, tag_id: int | None) -> None:
        self.path = str(path) + ".d"
        if os.path.exists(self.path):
            os.unlink(self.path)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(self.path)
        self.sock.setblocking(False)
        self.tag_id = tag_id
        self.last: tuple[float, np.ndarray] | None = None

    def poll(self) -> tuple[np.ndarray | None, float | None]:
        """(pixel, range) of the latest detection, or (None, None); a detection stays valid for 0.2 s."""
        latest = None
        while True:
            try:
                data = self.sock.recv(65536)
            except BlockingIOError:
                break
            latest = json.loads(data.decode("utf-8"))
        if latest is None:
            if self.last is None or time.monotonic() - self.last[0] > 0.2:
                return None, None
            return self.last[1], self.last[2]
        tags = [g for g in latest.get("tags", []) if self.tag_id is None or g["id"] == self.tag_id]
        if not tags:
            self.last = None
            return None, None
        px = quad_centre(tags[0]["corners"])
        rng = float(np.linalg.norm(tags[0]["t_cam"])) if tags[0].get("t_cam") else None
        self.last = (time.monotonic(), px, rng)
        return px, rng

    def close(self) -> None:
        self.sock.close()
        if os.path.exists(self.path):
            os.unlink(self.path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["sim-tag", "camera"], default="sim-tag")
    p.add_argument("--duration", type=float, default=12.0)
    p.add_argument("--rate", type=float, default=25.0, help="command rate (Hz); must beat the supervisor's watchdog")
    p.add_argument("--tag-id", type=int, default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--arm-config", default=str(REPO_ROOT / "configs" / "arm.yaml"))
    p.add_argument("--socket", default=str(REPO_ROOT / "run" / "cam.sock"),
                   help="detection socket to listen on (its .d is bound); use with scripts/detection_relay.py to share the stream")
    p.add_argument("--experiments", default=str(REPO_ROOT / "configs" / "experiments.yaml"))
    p.add_argument("--tag-pos", type=float, nargs=3, default=None, help="(sim-tag) tag position; default: experiments.yaml placement")
    args = p.parse_args()

    cfg = load_config(args.config); sup_cfg = load_config(args.arm_config); exp = load_config(args.experiments)
    sock = REPO_ROOT / str(sup_cfg.get("supervisor", {}).get("socket", "run/arm.sock"))
    if not sock.exists():
        print("supervisor socket not found: is arm_supervisor.py running?"); return 2

    def call(**kw):
        kw["source"] = "gaze_controller"; return send_command(sock, kw)

    st = call(cmd="status")
    if "active" not in st.get("unlocked", []):
        print("active mode is not unlocked in the supervisor UI (key A); refusing."); return 2
    if not st.get("sim") and args.source == "sim-tag":
        print("refusing: sim-tag source against the REAL arm makes no sense"); return 2

    ci = sup_cfg["camera"]["intrinsics"]
    intr = Intrinsics(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"], width=int(ci["width"]), height=int(ci["height"]))
    from arm_supervisor import build_sim_robot
    model_robot = build_sim_robot(cfg.get("arm", {}), None)          # only for the kinematic model
    fk = ForwardKinematics(model_robot.xml_path, "grasp_site")
    camc = sup_cfg["camera"]
    jac = CameraJacobian(fk, camc["body"], np.array(camc["t_body_cam"]), rpy_to_matrix(*camc["rpy_body_cam"]))
    gains = GazeGains(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in exp.get("gaze", {}).items()})
    ctrl = GazeController(jac, intr, gains)

    synth = None; tag = None; live = None
    if args.source == "sim-tag":
        q_now = np.array(st["q"])
        c, R = jac.pose(q_now)
        pos = np.array(args.tag_pos) if args.tag_pos else c + R[:, 2] * float(exp["tag"]["distance_m"])
        z = (c - pos) / np.linalg.norm(c - pos); x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
        tag = Tag(int(exp["tag"]["id"]), pos, np.column_stack([x, np.cross(z, x), z]), float(exp["tag"]["size_m"]))
        synth = SyntheticCamera(intr, sigma_px=float(exp["camera"]["sigma_px"]))
        print(f"[sim-tag] tag at {pos.round(3).tolist()}")
    else:
        live = LiveDetections(Path(args.socket), args.tag_id)
        print(f"[camera] listening for detections on {args.socket}.d")

    rep = call(cmd="set_mode", mode="active")
    print("active:", rep.get("msg"))
    if not rep.get("ok"):
        return 1
    t0 = time.monotonic(); period = 1.0 / args.rate; n = 0; seen = 0
    try:
        while time.monotonic() - t0 < args.duration:
            tick = time.monotonic()
            st = call(cmd="status")
            if st.get("mode") != "active":
                print(f"supervisor left active mode ({st.get('mode')}): stopping"); break
            q = np.array(st["q"])
            if synth is not None:
                x, y, z, w = st["cam_quat_xyzw"]; R = quat_wxyz_to_matrix([w, x, y, z]); c = np.array(st["cam_pos"])
                obs = synth.observe(c, R, tag)
                px = None if obs is None else quad_centre(obs["corners"])
                rng = None if obs is None else float(np.linalg.norm(obs["t_cam"]))
            else:
                px, rng = live.poll()
            qdot = ctrl.step(q, px, time.monotonic() - t0, range_m=rng)
            seen += px is not None
            call(cmd="velocity", qdot=qdot.tolist())
            n += 1
            if n % int(args.rate) == 0:
                e = ctrl.last.get("e"); print(f"t={time.monotonic() - t0:5.1f}s  tag {'seen' if px is not None else 'LOST'}  "
                                              f"pixel err {None if e is None else np.round(e * intr.fx, 1).tolist()} px  |qdot| {np.abs(qdot).max():.2f} rad/s  cam {np.round(st['cam_pos'], 3).tolist()}")
            time.sleep(max(0.0, period - (time.monotonic() - tick)))
    finally:
        call(cmd="set_mode", mode="hold")
        if live is not None:
            live.close()
        model_robot.close()
        print(f"done: {n} commands, tag seen in {seen}; supervisor back in hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
