#!/usr/bin/env python3
"""Write an absolute joint trajectory that brings the fingertips (grasp_site) to a point and back.

Used to show an estimated tag position on the bench: the arm goes from its current pose to
the point (minus a stand-off along an approach direction), holds, and returns. This script only
writes configs/trajectories/<name>.yaml; the arm moves only when the operator loads and starts it
through the supervisor (which previews it against the safety filter first).

    python scripts/make_reach_trajectory.py --q -1.64 0.0 0.56 -0.60 0.14 -0.03 \\
        --target -0.112 -0.563 0.136 --standoff 0.015 --approach 0 1 0 --hold-s 10

Inverse kinematics: damped least squares on the site position (3 constraints) with the
remaining freedom used to stay close to the current joint angles (null-space pull), on i2rt's
MuJoCo model. Joint limits are respected with a margin. No arm interface is imported.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eih.arm_safety import N_ARM, ForwardKinematics  # noqa: E402
from eih.config import load_config  # noqa: E402


def solve_ik(fk: ForwardKinematics, q0: np.ndarray, target: np.ndarray, margin: float, iters: int = 400,
             tips_dir: np.ndarray | None = None, body: str = "gripper") -> tuple[np.ndarray, float, float]:
    """Position IK for grasp_site; optionally also align the fingertip direction (from the gripper
    body origin to grasp_site) with tips_dir in the base frame. Returns (q, pos residual m, angle residual rad)."""
    import mujoco

    q = q0.copy()
    lo, hi = fk.joint_lo + margin, fk.joint_hi - margin
    jacp = np.zeros((3, fk.model.nv)); jacr = np.zeros((3, fk.model.nv))
    jbp = np.zeros((3, fk.model.nv)); jbr = np.zeros((3, fk.model.nv))
    bid = fk.body_id(body)
    want = None if tips_dir is None else np.asarray(tips_dir, float) / np.linalg.norm(tips_dir)
    ang = 0.0
    for _ in range(iters):
        p = fk.site_pos(q)
        e = target - p
        mujoco.mj_comPos(fk.model, fk.data)              # cdof, needed by the Jacobians (site_pos ran mj_kinematics at q)
        mujoco.mj_jacSite(fk.model, fk.data, jacp, jacr, fk.site_id)
        J = jacp[:, :N_ARM]; err = e
        if want is not None:
            # fingertip direction = unit vector from the gripper body origin to grasp_site (world frame);
            # its Jacobian is (I - d d^T)/|v| (J_site - J_body), with v the un-normalised vector.
            v = fk.data.site_xpos[fk.site_id] - fk.data.xpos[bid]
            dvec = v / np.linalg.norm(v)
            ang = float(np.arccos(np.clip(dvec @ want, -1, 1)))
            mujoco.mj_jacBody(fk.model, fk.data, jbp, jbr, bid)
            J_dir = (np.eye(3) - np.outer(dvec, dvec)) @ (jacp[:, :N_ARM] - jbp[:, :N_ARM]) / np.linalg.norm(v)
            J = np.vstack([J, J_dir])
            err = np.concatenate([e, want - dvec])
        if np.linalg.norm(e) < 1e-5 and ang < 1e-3:
            break
        lam = 0.02
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(J.shape[0]), err)
        N = np.eye(N_ARM) - np.linalg.pinv(J) @ J
        dq += 0.1 * (N @ (q0 - q))                       # stay near the start pose
        step = np.clip(dq, -0.05, 0.05)
        q = np.clip(q + step, lo, hi)
    return q, float(np.linalg.norm(target - fk.site_pos(q))), ang


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--q", type=float, nargs=6, required=True, help="current joint angles (rad), from arm_client.py status")
    p.add_argument("--target", type=float, nargs=3, required=True, help="point for the fingertips, base frame (m)")
    p.add_argument("--standoff", type=float, default=0.015, help="stop this far before the target along --approach (m)")
    p.add_argument("--approach", type=float, nargs=3, default=[0.0, 1.0, 0.0], help="direction from the target towards the arm (base frame)")
    p.add_argument("--move-s", type=float, default=6.0)
    p.add_argument("--hold-s", type=float, default=10.0)
    p.add_argument("--name", default="reach_point")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--margin", type=float, default=0.08, help="joint-limit margin for the IK (rad)")
    p.add_argument("--tips-dir", type=float, nargs=3, default=None,
                   help="desired fingertip direction in the base frame, e.g. 0 -1 0 = gripper horizontal pointing at the tag")
    args = p.parse_args()

    from arm_supervisor import build_sim_robot   # kinematic model only
    fk = ForwardKinematics(build_sim_robot(load_config(args.config).get("arm", {}), None).xml_path, "grasp_site")
    q0 = np.asarray(args.q, float)
    a = np.asarray(args.approach, float); a /= np.linalg.norm(a)
    goal = np.asarray(args.target, float) + args.standoff * a
    q1, resid, ang = solve_ik(fk, q0, goal, args.margin, tips_dir=args.tips_dir)
    p0, p1 = fk.site_pos(q0), fk.site_pos(q1)
    if args.tips_dir:
        print(f"fingertip direction: {np.degrees(ang):.1f} deg from {args.tips_dir}")
    print(f"fingertips now {p0.round(4).tolist()} -> goal {goal.round(4).tolist()} (target {np.asarray(args.target).round(4).tolist()} + {args.standoff} m stand-off)")
    print(f"IK: q {q1.round(4).tolist()}, residual {resid * 1e3:.2f} mm, max joint change {np.abs(q1 - q0).max():.3f} rad, "
          f"min limit margin {min((q1 - fk.joint_lo).min(), (fk.joint_hi - q1).min()):.3f} rad")
    if resid > 0.003 or ang > np.radians(3):
        print("IK did not reach the goal within 3 mm / 3 deg; not writing the trajectory"); return 2
    out = REPO_ROOT / "configs" / "trajectories" / f"{args.name}.yaml"
    fmt = lambda q: "[" + ", ".join(f"{v:.4f}" for v in q) + "]"
    head = (f"# Fingertips to {goal.round(4).tolist()} (estimate {np.asarray(args.target).round(4).tolist()} with {args.standoff} m stand-off "
            f"along {a.round(2).tolist()}). Generated by make_reach_trajectory.py.\n")
    if args.hold_s > 0:
        out.write_text(head + f"name: {args.name}\nrelative: false\nwaypoints:\n"
                       f"  - {{ q: {fmt(q1)}, duration_s: {args.move_s} }}\n"
                       f"  - {{ q: {fmt(q1)}, duration_s: {args.hold_s} }}\n"
                       f"  - {{ q: {fmt(q0)}, duration_s: {args.move_s} }}\n")
    else:   # go there and stay (the supervisor holds at the last waypoint); <name>_back.yaml returns
        out.write_text(head + f"name: {args.name}\nrelative: false\nwaypoints:\n"
                       f"  - {{ q: {fmt(q1)}, duration_s: {args.move_s} }}\n")
        back = out.with_name(f"{args.name}_back.yaml")
        back.write_text(f"# Return from {args.name} to the start pose. Generated by make_reach_trajectory.py.\n"
                        f"name: {args.name}_back\nrelative: false\nwaypoints:\n"
                        f"  - {{ q: {fmt(q0)}, duration_s: {args.move_s} }}\n")
        print(f"written {back}")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
