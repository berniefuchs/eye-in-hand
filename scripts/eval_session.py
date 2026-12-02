#!/usr/bin/env python3
"""Run the estimators on a session (simulated or real) and report convergence against truth.

    python scripts/eval_session.py data/arm_..._sim                 # all estimators, with range
    python scripts/eval_session.py data/arm_..._sim --bearing-only
    python scripts/eval_session.py data/arm_..._sim --p0 0.3 0.0 0.1   # initial estimate (base frame)

Truth comes from truth.json (simulated sessions) or --truth x y z (e.g. probed).
Metrics: final error, time until the error stays below --tol, EKF NEES.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eih.estimators import EKF, EKFNoise, LeastSquaresObserver, NonlinearObserver, ObserverGains  # noqa: E402
from eih.sim_camera import range_sigma  # noqa: E402
from eih.session import Session  # noqa: E402


def time_to_converge(t: np.ndarray, err: np.ndarray, tol: float) -> float | None:
    """First time after which the error never exceeds tol again; None if it never settles."""
    above = np.where(err > tol)[0]
    if len(above) == 0:
        return float(t[0])
    last = above[-1]
    return None if last == len(err) - 1 else float(t[last + 1])


def evaluate(session: Session, p0: np.ndarray, truth: np.ndarray | None, use_range: bool, tol: float, tag_id: int | None = None, k_t: float | None = None) -> dict:
    ms = session.measurements(tag_id=tag_id, use_range=use_range)
    if not ms:
        raise SystemExit("no measurements with a camera pose in this session")
    intr = session.intrinsics
    sigma_px = float(session.camera_info.get("sigma_px", 1.0))
    tag_size = float(session.camera_info.get("tag_size_m", 0.08) or 0.08)
    dist0 = float(ms[0].range_m) if ms[0].range_m else 0.5
    e0 = float(np.linalg.norm(p0 - truth)) if truth is not None else 0.25
    noise = EKFNoise(sigma_px=sigma_px, sigma_range=range_sigma(dist0, sigma_px, intr.fx, tag_size))
    ests = [NonlinearObserver(p0, intr, gains=ObserverGains(k_t=k_t) if k_t else None), LeastSquaresObserver(p0, intr), EKF(p0, intr, P0=max(e0, 0.05)**2, noise=noise)]
    t = np.array([m.t for m in ms])
    out = {"n_measurements": len(ms), "duration_s": float(t[-1] - t[0]), "use_range": use_range, "estimators": {}}
    for est in ests:
        traj = np.array([est.update(m).copy() for m in ms])
        rec = {"final": traj[-1].round(4).tolist()}
        if truth is not None:
            err = np.linalg.norm(traj - truth, axis=1)
            rec.update({"final_error_m": float(err[-1]), "initial_error_m": float(np.linalg.norm(p0 - truth)),
                        "t_converge_s": time_to_converge(t, err, tol), "err_curve": err.round(5).tolist(), "t_curve": np.asarray(t).round(3).tolist()})
            if isinstance(est, EKF):
                rec["nees"] = est.nees(truth)
        out["estimators"][est.name] = rec
    return out


def _clock(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9).strftime("%H:%M:%S")


def _parse_time(text: str | None, day_ns: int) -> int | None:
    """'HH:MM:SS' on the day of day_ns (local clock) or a full ISO time -> UNIX ns."""
    if not text:
        return None
    if len(text) <= 8 and text.count(":") == 2:
        d = datetime.fromtimestamp(day_ns / 1e9)
        hh, mm, ss = (float(x) for x in text.split(":"))
        d = d.replace(hour=int(hh), minute=int(mm), second=int(ss), microsecond=int((ss % 1) * 1e6))
        return int(d.timestamp() * 1e9)
    return int(datetime.fromisoformat(text).timestamp() * 1e9)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session")
    p.add_argument("--camera-session", default=None, help="separate camera-stream folder (data/cam_<ts>) if the stream logged on its own")
    p.add_argument("--p0", type=float, nargs=3, default=None, help="initial estimate (default: truth + [0.2, 0.15, -0.1])")
    p.add_argument("--truth", type=float, nargs=3, default=None)
    p.add_argument("--tag-id", type=int, default=None)
    p.add_argument("--bearing-only", action="store_true")
    p.add_argument("--tol", type=float, default=0.01, help="convergence tolerance (m)")
    p.add_argument("--json", default=None, help="write the full result (incl. error curves) here")
    p.add_argument("--rerun", action="store_true", help="replay the session with the estimates into a rerun web viewer (ports from configs/arm.yaml)")
    p.add_argument("--rrd", default=None, help="with --rerun: save the recording to this .rrd file instead of serving")
    p.add_argument("--speed", type=float, default=1.0, help="with --rerun: playback speed (0 = as fast as possible)")
    p.add_argument("--from", dest="t_from", default=None, help="window start, local clock HH:MM:SS (session day) or ISO time")
    p.add_argument("--to", dest="t_to", default=None, help="window end, same format")
    p.add_argument("--segment", default=None,
                   help="use one mode interval from events.jsonl instead of --from/--to: e.g. scripted:1 (first scripted run), "
                        "scripted:2, active:1, hold:3 (hold intervals count from the session start); list with --segments")
    p.add_argument("--segments", action="store_true", help="list the mode intervals of the session and exit")
    p.add_argument("--recompute-cam-pose", action="store_true",
                   help="recompute the camera pose from the logged joint angles with the hand-eye offset in --arm-config "
                        "(for sessions logged before a (re)calibration)")
    p.add_argument("--arm-config", default="configs/arm.yaml")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--k-t", type=float, default=None, help="gradient observer transverse gain k_t (1/s); default from eih.estimators.ObserverGains")
    p.add_argument("--tag-size", type=float, default=None,
                   help="true tag size (m); rescales the logged PnP ranges if the stream ran with another size (camera_info.json)")
    args = p.parse_args()

    cam_dir = None if not args.camera_session else (Path(args.camera_session) if Path(args.camera_session).is_absolute() else REPO_ROOT / args.camera_session)
    s = Session.load(args.session if Path(args.session).is_absolute() else REPO_ROOT / args.session, cam_dir)
    print(s.summary())
    if args.tag_size:
        k = s.rescale_tag_size(args.tag_size)
        print(f"tag size {args.tag_size} m: PnP ranges rescaled by {k:.5f}")
    if args.recompute_cam_pose:
        from eih.arm_safety import ForwardKinematics
        from eih.config import load_config
        from eih.frames import rpy_to_matrix
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        from arm_supervisor import build_sim_robot   # only for the kinematic model path

        camc = load_config(args.arm_config)["camera"]
        fk = ForwardKinematics(build_sim_robot(load_config(args.config).get("arm", {}), None).xml_path, "grasp_site")
        n = s.recompute_camera_poses(fk, camc["body"], np.asarray(camc["t_body_cam"], float), rpy_to_matrix(*camc["rpy_body_cam"]))
        print(f"camera poses recomputed for {n} ticks with t_body_cam {camc['t_body_cam']} rpy {camc['rpy_body_cam']}")
    if args.segments:
        counts: dict[str, int] = {}
        for mode, t0, t1 in s.mode_segments():
            counts[mode] = counts.get(mode, 0) + 1
            n_cam = sum(1 for r in s.camera if t0 <= int(r["host_ts_ns"]) <= t1)
            print(f"  {mode}:{counts[mode]:<2d} {_clock(t0)} - {_clock(t1)}  {(t1 - t0) / 1e9:6.1f} s  {n_cam} camera frames")
        return 0
    if args.segment:
        mode, _, k = args.segment.partition(":")
        k = int(k or 1)
        segs = [(a, b) for m, a, b in s.mode_segments() if m == mode]
        if k < 1 or k > len(segs):
            print(f"no segment {args.segment}; the session has {len(segs)} '{mode}' interval(s), see --segments"); return 2
        s = s.window(*segs[k - 1])
        print(f"segment {args.segment}: {_clock(segs[k - 1][0])} - {_clock(segs[k - 1][1])}, {len(s.camera)} camera frames")
    elif args.t_from or args.t_to:
        day = s.state[0]["host_ts_ns"] if s.state else 0
        s = s.window(_parse_time(args.t_from, day), _parse_time(args.t_to, day))
        print(f"window {args.t_from} - {args.t_to}: {len(s.camera)} camera frames")
    truth = None
    if args.truth is not None:
        truth = np.array(args.truth)
    elif s.truth.get("tags"):
        tid = args.tag_id if args.tag_id is not None else int(next(iter(s.truth["tags"])))
        truth = np.array(s.truth["tags"][str(tid)])
    p0 = np.array(args.p0) if args.p0 is not None else (truth + np.array([0.2, 0.15, -0.1]) if truth is not None else np.array([0.5, 0.0, 0.2]))
    res = evaluate(s, p0, truth, not args.bearing_only, args.tol, args.tag_id, args.k_t)
    print(f"{res['n_measurements']} measurements over {res['duration_s']:.1f} s, {'bearing + range' if res['use_range'] else 'bearing only'}, "
          f"initial error {np.linalg.norm(p0 - truth) if truth is not None else float('nan'):.3f} m, truth {None if truth is None else truth.round(3).tolist()}")
    for name, r in res["estimators"].items():
        line = f"  {name:12s} final {r['final']}"
        if "final_error_m" in r:
            tc = r["t_converge_s"]
            line += f"  error {r['final_error_m'] * 1000:6.1f} mm  converged(<{args.tol * 100:.0f} cm) at {'never' if tc is None else f'{tc:.1f} s'}"
            if "nees" in r:
                line += f"  NEES {r['nees']:.1f}"
        print(line)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    if args.rerun:
        replay_to_rerun(s, p0, truth, not args.bearing_only, args.tag_id, args.rrd, args.speed)
    return 0


def replay_to_rerun(session: Session, p0: np.ndarray, truth: np.ndarray | None, use_range: bool, tag_id: int | None,
                    rrd: str | None, speed: float) -> None:
    """Log the recorded arm, the observed tag and the three estimators' running estimates on one timeline."""
    import time
    import urllib.parse

    import rerun as rr

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from arm_supervisor import build_sim_robot
    from eih.arm_safety import ForwardKinematics
    from eih.config import load_config
    from eih.frames import rpy_to_matrix
    from eih.rerun_arm import ArmRerunLogger, log_estimates, log_tag_observation, log_tag_truth

    sup_cfg = load_config(REPO_ROOT / "configs" / "arm.yaml")
    arm_cfg = load_config().get("arm", {})
    robot = build_sim_robot(arm_cfg, None)
    fk = ForwardKinematics(robot.xml_path, "grasp_site")
    lg = ArmRerunLogger(fk, sup_cfg["camera"]["body"], sup_cfg["camera"]["intrinsics"])
    rr.init("eih", recording_id=lg.recording_id)
    if rrd:
        rr.save(rrd)
    else:
        rcfg = sup_cfg.get("rerun", {})
        uri = rr.serve_grpc(grpc_port=int(rcfg.get("grpc_port", 9876)))
        rr.serve_web_viewer(web_port=int(rcfg.get("web_port", 9090)), open_browser=False, connect_to=uri)
        print(f"[rerun] open http://localhost:{rcfg.get('web_port', 9090)}/?url={urllib.parse.quote(uri, safe='')}")
    lg.log_static()
    if truth is not None:
        log_tag_truth(rr, truth, size_m=float(session.camera_info.get("tag_size_m", 0.08) or 0.08))

    intr = session.intrinsics
    sigma_px = float(session.camera_info.get("sigma_px", 1.0))
    tag_size = float(session.camera_info.get("tag_size_m", 0.08) or 0.08)
    ms = session.measurements(tag_id=tag_id, use_range=use_range)
    e0 = float(np.linalg.norm(p0 - truth)) if truth is not None else 0.25
    noise = EKFNoise(sigma_px=sigma_px, sigma_range=range_sigma(float(ms[0].range_m or 0.5), sigma_px, intr.fx, tag_size))
    ests = {"observer": NonlinearObserver(p0, intr), "ls_observer": LeastSquaresObserver(p0, intr), "ekf": EKF(p0, intr, P0=max(e0, 0.05) ** 2, noise=noise)}
    cam_recs = [r for r in session.camera if r.get("tags")]
    t_state = np.array([r["host_ts_ns"] for r in session.state], dtype=np.int64)
    t0_ns = cam_recs[0]["image_ts_ns"]
    wall0 = time.monotonic()
    for rec, m in zip(cam_recs, ms):
        ts_ns = int(rec["image_ts_ns"])
        k = min(max(int(np.searchsorted(t_state, ts_ns)) - 1, 0), len(session.state) - 1)
        st = session.state[k]
        lg.log_tick(ts_ns, np.array(st["q"]), None, st["mode"], None, (m.cam_pos, m.cam_R), [])
        g = rec["tags"][0]
        log_tag_observation(rr, ts_ns, m.cam_pos, m.cam_R, None if g.get("t_cam") is None else np.asarray(g["t_cam"]))
        log_estimates(rr, ts_ns, {n: (e.update(m).copy(), e.P.copy() if isinstance(e, EKF) else None) for n, e in ests.items()}, truth)
        if speed > 0:
            due = wall0 + (ts_ns - t0_ns) / 1e9 / speed
            while time.monotonic() < due:
                time.sleep(0.002)
    robot.close()
    if rrd:
        print(f"[rerun] saved {rrd}")
    else:
        print("[rerun] replay finished; the viewer stays up, Ctrl-C to quit")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    sys.exit(main())
