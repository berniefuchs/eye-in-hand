#!/usr/bin/env python3
"""Step 7: calibrate the synthetic camera against rendered images and the real AprilTag detector.

Renders the tag (MuJoCo, textured tag36h11) from a grid of distances, viewing
angles and azimuths, runs pupil_apriltags on every image, and compares with the
geometric camera: detection rate, corner noise (RMS distance between detected and
projected corners), range bias and scatter. Writes a table, a JSON summary and two
figures to data/render_check/<timestamp>/.

    python scripts/render_check.py
    python scripts/render_check.py --distances 0.3 0.5 0.8 --angles 0 30 60 --azimuths 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eih.camera import Intrinsics  # noqa: E402
from eih.config import load_config  # noqa: E402
from eih.render_camera import RenderedCamera  # noqa: E402
from eih.sim_camera import SyntheticCamera, Tag  # noqa: E402


def camera_pose(tag: Tag, dist: float, view_deg: float, azimuth_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Camera at `dist` from the tag centre, `view_deg` off the tag normal, looking at the tag centre, image x roughly horizontal."""
    n = tag.R[:, 2]
    u = tag.R[:, 0]; v = tag.R[:, 1]
    a, th = np.radians(azimuth_deg), np.radians(view_deg)
    dir_to_cam = np.cos(th) * n + np.sin(th) * (np.cos(a) * u + np.sin(a) * v)
    c = tag.pos + dist * dir_to_cam
    z = tag.pos - c; z /= np.linalg.norm(z)                       # optical axis towards the tag
    x = np.cross(z, n)
    if np.linalg.norm(x) < 1e-6:
        x = u.copy()
    x /= np.linalg.norm(x); y = np.cross(z, x)
    return c, np.column_stack([x, y, z])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--distances", type=float, nargs="+", default=[0.3, 0.45, 0.6, 0.8, 1.0])
    p.add_argument("--angles", type=float, nargs="+", default=[0, 15, 30, 45, 55, 65, 75])
    p.add_argument("--azimuths", type=int, default=4)
    p.add_argument("--tag-size", type=float, default=None)
    p.add_argument("--arm-config", default=str(REPO_ROOT / "configs" / "arm.yaml"))
    p.add_argument("--experiments", default=str(REPO_ROOT / "configs" / "experiments.yaml"))
    p.add_argument("--out", default=None)
    args = p.parse_args()

    sup_cfg = load_config(args.arm_config); exp = load_config(args.experiments)
    ci = sup_cfg["camera"]["intrinsics"]
    intr = Intrinsics(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"], width=int(ci["width"]), height=int(ci["height"]))
    size = args.tag_size or float(exp["tag"]["size_m"])
    tag = Tag(int(exp["tag"]["id"]), np.array([0.9, 0.0, 0.0]), np.eye(3), size)
    out_dir = Path(args.out) if args.out else REPO_ROOT / "data" / "render_check" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    from arm_supervisor import build_sim_robot
    robot = build_sim_robot(load_config().get("arm", {}), None)
    rc = RenderedCamera(robot.xml_path, tag, intr, hide_arm=True)
    geo = SyntheticCamera(rc.intr, sigma_px=0.0)
    rows = []
    t0 = time.time()
    samples = []
    for dist in args.distances:
        for ang in args.angles:
            for k in range(args.azimuths):
                az = 360.0 * k / args.azimuths + 10.0
                c, R = camera_pose(tag, dist, ang, az)
                obs = rc.observe(c, R)
                g = geo.observe(c, R, tag)
                row = {"dist": dist, "angle": ang, "azimuth": az, "detected": obs.detection is not None, "geo_visible": g is not None}
                if obs.detection is not None and g is not None:
                    det_c = np.asarray(obs.detection.corners); geo_c = np.asarray(g["corners"])
                    # match corners by nearest neighbour (the detector's order can rotate or mirror)
                    dmat = np.linalg.norm(det_c[:, None, :] - geo_c[None, :, :], axis=2)
                    err = float(np.sqrt(np.mean(dmat.min(axis=1) ** 2)))
                    row["corner_rms_px"] = float(err)
                    row["range_err_m"] = float(np.linalg.norm(obs.detection.t_cam) - dist)
                    row["margin"] = float(obs.detection.decision_margin)
                rows.append(row)
                if k == 0 and dist in (0.45,) and ang in (0, 45, 65):
                    samples.append((f"{dist:.2f}m_{ang:.0f}deg", obs.image))
    rc.close(); robot.close()
    n = len(rows); el = time.time() - t0
    print(f"{n} renders in {el:.0f} s ({el / n * 1000:.0f} ms each)")

    # ---- summaries
    det = [r for r in rows if r["detected"] and "corner_rms_px" in r]
    by_angle = {a: np.mean([r["detected"] for r in rows if r["angle"] == a]) for a in args.angles}
    by_dist = {d: np.mean([r["detected"] for r in rows if r["dist"] == d]) for d in args.distances}
    corner = np.array([r["corner_rms_px"] for r in det]); rerr = np.array([r["range_err_m"] for r in det])
    near = [r for r in det if r["angle"] <= 45]
    summary = {
        "n": n, "detected": len(det), "detection_rate_by_angle_deg": {str(k): float(v) for k, v in by_angle.items()},
        "detection_rate_by_distance_m": {str(k): float(v) for k, v in by_dist.items()},
        "corner_rms_px_median": float(np.median(corner)) if len(corner) else None,
        "corner_rms_px_p90": float(np.percentile(corner, 90)) if len(corner) else None,
        "range_err_mean_m_le45deg": float(np.mean([r["range_err_m"] for r in near])) if near else None,
        "range_err_std_m_le45deg": float(np.std([r["range_err_m"] for r in near])) if near else None,
        "range_err_by_dist_le45deg": {str(d): {"mean_mm": float(1000 * np.mean([r["range_err_m"] for r in near if r["dist"] == d])),
                                                "std_mm": float(1000 * np.std([r["range_err_m"] for r in near if r["dist"] == d]))}
                                      for d in args.distances if any(r["dist"] == d for r in near)},
        "max_view_angle_fully_detected_deg": max([a for a in args.angles if by_angle[a] >= 0.99], default=None),
    }
    (out_dir / "summary.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    lines = [f"# Rendered-camera check ({datetime.now():%Y-%m-%d %H:%M}), tag {size * 100:.0f} cm, {n} renders", "",
             "| view angle (deg) | detection rate |", "|---|---|"] + [f"| {a:.0f} | {100 * by_angle[a]:.0f}% |" for a in args.angles] + [
             "", "| distance (m) | detection rate | range error mean (std), angles <= 45 deg |", "|---|---|---|"] + [
             f"| {d} | {100 * by_dist[d]:.0f}% | {summary['range_err_by_dist_le45deg'].get(str(d), {}).get('mean_mm', float('nan')):.1f} mm ({summary['range_err_by_dist_le45deg'].get(str(d), {}).get('std_mm', float('nan')):.1f}) |" for d in args.distances] + [
             "", f"Corner error vs geometric projection: median {summary['corner_rms_px_median']:.2f} px, p90 {summary['corner_rms_px_p90']:.2f} px.",
             f"Fully detected up to {summary['max_view_angle_fully_detected_deg']} deg viewing angle."]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[2:]))

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(args.angles, [100 * by_angle[a] for a in args.angles], "o-"); ax[0].set_xlabel("viewing angle (deg)"); ax[0].set_ylabel("detection rate (%)"); ax[0].set_ylim(-5, 105); ax[0].grid(alpha=.3)
    for d in args.distances:
        pts = [(r["angle"], r["corner_rms_px"]) for r in det if r["dist"] == d]
        if pts:
            ax[1].plot(*zip(*sorted(pts)), ".", label=f"{d} m")
    ax[1].set_xlabel("viewing angle (deg)"); ax[1].set_ylabel("corner RMS error (px)"); ax[1].set_yscale("log"); ax[1].grid(alpha=.3, which="both"); ax[1].legend(fontsize=7)
    for d in args.distances:
        pts = [(r["angle"], 1000 * r["range_err_m"]) for r in det if r["dist"] == d]
        if pts:
            ax[2].plot(*zip(*sorted(pts)), ".", label=f"{d} m")
    ax[2].axhline(0, color="k", lw=.6); ax[2].set_xlabel("viewing angle (deg)"); ax[2].set_ylabel("range error (mm)"); ax[2].grid(alpha=.3); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out_dir / "render_check.png", dpi=140); plt.close(fig)
    if samples:
        strip = np.hstack([cv2.resize(img, (480, 300)) for _, img in samples])
        for i, (name, _) in enumerate(samples):
            cv2.putText(strip, name, (10 + 480 * i, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
        cv2.imwrite(str(out_dir / "samples.png"), strip)
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
