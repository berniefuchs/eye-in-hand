#!/usr/bin/env python3
"""Write a synthetic camera.jsonl (+ camera_info.json, truth.json) for a recorded or simulated session.

Uses the camera poses the supervisor logged in state.jsonl, so the "camera" sees
exactly what a camera on the simulated (or real) arm would have seen of a tag
placed at --tag-pos, with the Nano's intrinsics and Gaussian pixel noise.

    python scripts/sim_camera_from_session.py data/arm_20261122_..._sim --tag-pos 0.45 -0.25 0.15 --sigma-px 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eih.camera import Intrinsics  # noqa: E402
from eih.config import load_config  # noqa: E402
from eih.frames import quat_wxyz_to_matrix  # noqa: E402
from eih.sim_camera import SyntheticCamera, Tag  # noqa: E402


def tag_facing(cam_pos_mean: np.ndarray, tag_pos: np.ndarray) -> np.ndarray:
    """Tag rotation whose normal (+z) points from the tag towards the mean camera position."""
    z = cam_pos_mean - tag_pos
    z = z / np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session")
    p.add_argument("--tag-pos", type=float, nargs=3, required=True, help="tag centre in the base frame (m)")
    p.add_argument("--tag-id", type=int, default=7)
    p.add_argument("--tag-size", type=float, default=0.08)
    p.add_argument("--sigma-px", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arm-config", default=str(REPO_ROOT / "configs" / "arm.yaml"))
    args = p.parse_args()

    session = Path(args.session)
    if not session.is_absolute():
        session = REPO_ROOT / session
    rows = [json.loads(l) for l in (session / "state.jsonl").open() if l.strip()]
    rows = [r for r in rows if r.get("cam_pos") is not None]
    if not rows:
        print("state.jsonl has no camera poses"); return 1
    ci = load_config(args.arm_config)["camera"]["intrinsics"]
    intr = Intrinsics(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"], width=int(ci["width"]), height=int(ci["height"]))
    cam = SyntheticCamera(intr, sigma_px=args.sigma_px, seed=args.seed)
    tag_pos = np.array(args.tag_pos, float)
    tag = Tag(args.tag_id, tag_pos, tag_facing(np.mean([r["cam_pos"] for r in rows], axis=0), tag_pos), args.tag_size)

    n_seen = 0
    with (session / "camera.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            x, y, z, w = r["cam_quat_xyzw"]
            R = quat_wxyz_to_matrix(np.array([w, x, y, z]))
            obs = cam.observe(np.array(r["cam_pos"]), R, tag)
            rec = {"jetson_time": r["t"], "frame": r["tick"], "image_ts_ns": r["host_ts_ns"] - 40_000_000, "host_ts_ns": r["host_ts_ns"],
                   "latency_ms": 0.0, "tags": [obs] if obs else []}
            n_seen += bool(obs)
            f.write(json.dumps(rec) + "\n")
    (session / "camera_info.json").write_text(json.dumps({"source": "synthetic", "intrinsics": {**ci, "disto": []},
                                                           "tag_family": "tag36h11", "tag_size_m": args.tag_size, "sigma_px": args.sigma_px}, indent=1))
    (session / "truth.json").write_text(json.dumps({"tags": {str(args.tag_id): tag_pos.tolist()}, "tag_size_m": args.tag_size}, indent=1))
    print(f"wrote {session / 'camera.jsonl'}: {len(rows)} frames, tag visible in {n_seen}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
