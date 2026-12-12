#!/usr/bin/env python3
"""Live estimators: run the observers and the EKF on live detections and show them in the supervisor's rerun viewer.

Reads the camera pose from the running supervisor (status over run/arm.sock) and
detections either from scripts/camera_stream.py (--source camera, datagram socket)
or from a synthetic tag projected through the live camera pose (--source sim-tag).
Joins the supervisor's rerun recording when it has one (start the supervisor with
--rerun), so the estimates, the arm and the camera share one timeline. Never
commands anything.

    python scripts/live_estimator.py --source sim-tag --duration 30       # with arm_supervisor.py --sim --rerun
    python scripts/live_estimator.py --source camera --truth 0.98 0.0 0.05  # bench: truth from probing, if known
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eih.arm_supervisor import send_command  # noqa: E402
from eih.camera import Intrinsics  # noqa: E402
from eih.config import load_config  # noqa: E402
from eih.estimators import EKF, EKFNoise, LeastSquaresObserver, Measurement, NonlinearObserver  # noqa: E402
from eih.frames import quat_wxyz_to_matrix  # noqa: E402
from eih.rerun_arm import connect_to_supervisor_recording, log_estimates, log_tag_observation, log_tag_truth  # noqa: E402
from eih.sim_camera import SyntheticCamera, Tag, range_sigma  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["sim-tag", "camera"], default="sim-tag")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--rate", type=float, default=20.0)
    p.add_argument("--truth", type=float, nargs=3, default=None, help="true tag position if known (sim-tag: placed automatically)")
    p.add_argument("--p0", type=float, nargs=3, default=None, help="initial estimate (default: truth or first ray + 0.25 m offset)")
    p.add_argument("--bearing-only", action="store_true")
    p.add_argument("--tag-id", type=int, default=None)
    p.add_argument("--arm-config", default=str(REPO_ROOT / "configs" / "arm.yaml"))
    p.add_argument("--socket", default=str(REPO_ROOT / "run" / "cam.sock"),
                   help="detection socket to listen on (its .d is bound); use with scripts/detection_relay.py to share the stream")
    p.add_argument("--experiments", default=str(REPO_ROOT / "configs" / "experiments.yaml"))
    args = p.parse_args()

    sup_cfg = load_config(args.arm_config); exp = load_config(args.experiments)
    sock = REPO_ROOT / str(sup_cfg.get("supervisor", {}).get("socket", "run/arm.sock"))
    if not sock.exists():
        print("supervisor socket not found: is arm_supervisor.py running?"); return 2

    def status():
        return send_command(sock, {"cmd": "status", "source": "live_estimator"})

    st = status()
    if not (st.get("rerun_uri") and st.get("recording_id")):
        print("the supervisor has no rerun server (start it with --rerun); nothing to show"); return 2
    rr = connect_to_supervisor_recording(st["rerun_uri"], st["recording_id"])
    ci = sup_cfg["camera"]["intrinsics"]
    intr = Intrinsics(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"], width=int(ci["width"]), height=int(ci["height"]))
    sigma_px = float(exp["camera"]["sigma_px"]); tag_size = float(exp["tag"]["size_m"])

    def cam_pose(st):
        x, y, z, w = st["cam_quat_xyzw"]; return np.array(st["cam_pos"]), quat_wxyz_to_matrix([w, x, y, z])

    synth = tag = live = None
    truth = np.array(args.truth) if args.truth else None
    if args.source == "sim-tag":
        c, R = cam_pose(st)
        pos = truth if truth is not None else c + R[:, 2] * float(exp["tag"]["distance_m"])
        z = (c - pos) / np.linalg.norm(c - pos); x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
        tag = Tag(int(exp["tag"]["id"]), pos, np.column_stack([x, np.cross(z, x), z]), tag_size)
        synth = SyntheticCamera(intr, sigma_px=sigma_px); truth = pos
    else:
        from gaze_controller import LiveDetections
        live = LiveDetections(Path(args.socket), args.tag_id)
    if truth is not None:
        log_tag_truth(rr, truth, size_m=tag_size, tag_id=int(exp["tag"]["id"]))

    ests = None; t0 = time.monotonic(); n = 0; period = 1.0 / args.rate
    while time.monotonic() - t0 < args.duration:
        tick = time.monotonic()
        st = status(); c, R = cam_pose(st); host_ns = time.time_ns()
        if synth is not None:
            obs = synth.observe(c, R, tag)
            px = None if obs is None else np.mean(obs["corners"], axis=0)
            rng = None if obs is None else float(np.linalg.norm(obs["t_cam"]))
            t_cam = None if obs is None else np.asarray(obs["t_cam"])
        else:
            px, rng = live.poll(); t_cam = None if px is None else None
        log_tag_observation(rr, host_ns, c, R, t_cam)
        if px is not None:
            m = Measurement(t=time.monotonic() - t0, cam_pos=c, cam_R=R, pixel=px, range_m=None if args.bearing_only else rng)
            if ests is None:
                d = m.bearing_base(intr); r0 = rng if rng else 0.5
                p0 = np.array(args.p0) if args.p0 else c + d * r0 + np.array([0.15, 0.15, -0.1])
                noise = EKFNoise(sigma_px=sigma_px, sigma_range=range_sigma(r0, sigma_px, intr.fx, tag_size))
                ests = {"observer": NonlinearObserver(p0, intr), "ls_observer": LeastSquaresObserver(p0, intr), "ekf": EKF(p0, intr, P0=0.25 ** 2, noise=noise)}
                print(f"estimators started at p0 {p0.round(3).tolist()}")
            log_estimates(rr, host_ns, {k: (e.update(m).copy(), e.P.copy() if isinstance(e, EKF) else None) for k, e in ests.items()}, truth)
            n += 1
            if n % int(args.rate) == 0 and truth is not None:
                print("  " + "  ".join(f"{k} {np.linalg.norm(e.p_hat - truth) * 100:5.1f} cm" for k, e in ests.items()))
        time.sleep(max(0.0, period - (time.monotonic() - tick)))
    if live is not None:
        live.close()
    print(f"done: {n} updates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
