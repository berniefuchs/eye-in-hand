#!/usr/bin/env python3
"""Hand-eye calibration from a recorded session: flange-to-camera transform for configs/arm.yaml.

Needs a session with the supervisor's state.jsonl (joint angles) and the camera
stream's camera.jsonl (tag poses from the AprilTag solve) recorded while the arm
visited varied wrist orientations with the tag in view (configs/trajectories/calib_poses.yaml).

    python scripts/hand_eye.py data/arm_<session>            # solve, print residuals and the YAML lines
    python scripts/hand_eye.py data/arm_<session> --write    # also write camera.t_body_cam / rpy_body_cam into configs/arm.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eih.arm_safety import ForwardKinematics  # noqa: E402
from eih.config import load_config  # noqa: E402
from eih.hand_eye import _T, _log_so3, solve_hand_eye, tag_T_from_record  # noqa: E402
from eih.session import Session  # noqa: E402


def joint_at(state: list[dict], t_state: np.ndarray, ts_ns: int) -> np.ndarray | None:
    if ts_ns < t_state[0] or ts_ns > t_state[-1]:
        return None
    k = min(max(int(np.searchsorted(t_state, ts_ns, side="right")) - 1, 0), len(state) - 2)
    a = (ts_ns - t_state[k]) / max(t_state[k + 1] - t_state[k], 1)
    return (1 - a) * np.array(state[k]["q"]) + a * np.array(state[k + 1]["q"])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session")
    p.add_argument("--camera-session", default=None, help="separate camera-stream folder (data/cam_<ts>) if the stream logged on its own")
    p.add_argument("--tag-id", type=int, default=None)
    p.add_argument("--min-sep-deg", type=float, default=6.0, help="minimum flange rotation between selected frames")
    p.add_argument("--max-frames", type=int, default=60)
    p.add_argument("--still-only", action="store_true", help="use only frames where the arm was stationary (no motion blur, no camera/encoder lag)")
    p.add_argument("--still-window-s", type=float, default=0.25, help="stationary = joints moved < 0.002 rad over +- this window")
    p.add_argument("--write", action="store_true", help="write the result into configs/arm.yaml (camera section)")
    p.add_argument("--arm-config", default=str(REPO_ROOT / "configs" / "arm.yaml"))
    p.add_argument("--tag-size", type=float, default=None, help="true tag size (m) if the stream logged with another size (rescales t_cam)")
    args = p.parse_args()

    cam_dir = None if not args.camera_session else (Path(args.camera_session) if Path(args.camera_session).is_absolute() else REPO_ROOT / args.camera_session)
    s = Session.load(args.session if Path(args.session).is_absolute() else REPO_ROOT / args.session, cam_dir)
    if args.tag_size:
        print(f"tag size {args.tag_size} m: PnP ranges rescaled by {s.rescale_tag_size(args.tag_size):.5f}")
    print(s.summary())
    sup_cfg = load_config(args.arm_config)
    body = str(sup_cfg["camera"].get("body", "gripper"))
    from arm_supervisor import build_sim_robot
    robot = build_sim_robot(load_config().get("arm", {}), None)
    fk = ForwardKinematics(robot.xml_path, "grasp_site")

    t_state = np.array([r["host_ts_ns"] for r in s.state], dtype=np.int64)
    flange_T, tag_T, used = [], [], []
    last_R = None
    for rec in s.camera:
        tags = [g for g in (rec.get("tags") or []) if args.tag_id is None or g["id"] == args.tag_id]
        if not tags:
            continue
        q = joint_at(s.state, t_state, int(rec["image_ts_ns"]))
        if q is None:
            continue
        if args.still_only:
            w = int(args.still_window_s * 1e9)
            q_a = joint_at(s.state, t_state, int(rec["image_ts_ns"]) - w)
            q_b = joint_at(s.state, t_state, int(rec["image_ts_ns"]) + w)
            if q_a is None or q_b is None or np.abs(q_b[:6] - q_a[:6]).max() > 0.002:
                continue
        pb, Rb = fk.body_pose(q, body)
        if last_R is not None and np.degrees(np.linalg.norm(_log_so3(last_R.T @ Rb))) < args.min_sep_deg:
            continue
        B = tag_T_from_record(tags[0])
        if B is None:
            continue
        flange_T.append(_T(Rb, pb)); tag_T.append(B); used.append(rec["frame"]); last_R = Rb
        if len(flange_T) >= args.max_frames:
            break
    robot.close()
    print(f"selected {len(flange_T)} frames with >= {args.min_sep_deg} deg of flange rotation between them")
    if len(flange_T) < 3:
        print("not enough poses; record more wrist orientations with the tag in view"); return 1
    res = solve_hand_eye(flange_T, tag_T)
    print(f"pairs used: {res.n_pairs}")
    print(f"flange <- camera: t = {np.round(res.t, 4).tolist()} m, rpy = {np.round(res.rpy, 4).tolist()} rad "
          f"({np.round(np.degrees(res.rpy), 2).tolist()} deg)")
    print(f"tag in base frame: {np.round(res.tag_in_base, 4).tolist()} m")
    print(f"residual of the tag position across frames: median {np.median(res.residual_mm):.1f} mm, p90 {np.percentile(res.residual_mm, 90):.1f} mm, "
          f"max {res.residual_mm.max():.1f} mm; rotation residual {res.rot_residual_deg:.2f} deg RMS")
    print("\nconfigs/arm.yaml -> camera:")
    print(f"  t_body_cam: [{res.t[0]:.4f}, {res.t[1]:.4f}, {res.t[2]:.4f}]")
    print(f"  rpy_body_cam: [{res.rpy[0]:.4f}, {res.rpy[1]:.4f}, {res.rpy[2]:.4f}]")
    if args.write:
        import re
        cfg_path = Path(args.arm_config); txt = cfg_path.read_text()
        txt = re.sub(r"(\n  t_body_cam:)[^\n]*", f"\\1 [{res.t[0]:.4f}, {res.t[1]:.4f}, {res.t[2]:.4f}]   # hand-eye {s.path.name}", txt, count=1)
        txt = re.sub(r"(\n  rpy_body_cam:)[^\n]*", f"\\1 [{res.rpy[0]:.4f}, {res.rpy[1]:.4f}, {res.rpy[2]:.4f}]", txt, count=1)
        cfg_path.write_text(txt); print(f"written to {cfg_path}")
    (s.path / "hand_eye.json").write_text(json.dumps({"t_body_cam": res.t.tolist(), "rpy_body_cam": res.rpy.tolist(), "R": res.R.tolist(),
                                                      "tag_in_base": res.tag_in_base.tolist(), "n_frames": len(flange_T), "n_pairs": res.n_pairs,
                                                      "residual_mm": res.residual_mm.tolist(), "rot_residual_deg": res.rot_residual_deg, "frames": used}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
