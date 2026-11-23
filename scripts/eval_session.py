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
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eih.estimators import EKF, EKFNoise, LeastSquaresObserver, NonlinearObserver  # noqa: E402
from eih.sim_camera import range_sigma  # noqa: E402
from eih.session import Session  # noqa: E402


def time_to_converge(t: np.ndarray, err: np.ndarray, tol: float) -> float | None:
    """First time after which the error never exceeds tol again; None if it never settles."""
    above = np.where(err > tol)[0]
    if len(above) == 0:
        return float(t[0])
    last = above[-1]
    return None if last == len(err) - 1 else float(t[last + 1])


def evaluate(session: Session, p0: np.ndarray, truth: np.ndarray | None, use_range: bool, tol: float, tag_id: int | None = None) -> dict:
    ms = session.measurements(tag_id=tag_id, use_range=use_range)
    if not ms:
        raise SystemExit("no measurements with a camera pose in this session")
    intr = session.intrinsics
    sigma_px = float(session.camera_info.get("sigma_px", 1.0))
    tag_size = float(session.camera_info.get("tag_size_m", 0.08) or 0.08)
    dist0 = float(ms[0].range_m) if ms[0].range_m else 0.5
    e0 = float(np.linalg.norm(p0 - truth)) if truth is not None else 0.25
    noise = EKFNoise(sigma_px=sigma_px, sigma_range=range_sigma(dist0, sigma_px, intr.fx, tag_size))
    ests = [NonlinearObserver(p0, intr), LeastSquaresObserver(p0, intr), EKF(p0, intr, P0=max(e0, 0.05)**2, noise=noise)]
    t = np.array([m.t for m in ms])
    out = {"n_measurements": len(ms), "duration_s": float(t[-1] - t[0]), "use_range": use_range, "estimators": {}}
    for est in ests:
        traj = np.array([est.update(m).copy() for m in ms])
        rec = {"final": traj[-1].round(4).tolist()}
        if truth is not None:
            err = np.linalg.norm(traj - truth, axis=1)
            rec.update({"final_error_m": float(err[-1]), "initial_error_m": float(np.linalg.norm(p0 - truth)),
                        "t_converge_s": time_to_converge(t, err, tol), "err_curve": err.round(5).tolist()})
            if isinstance(est, EKF):
                rec["nees"] = est.nees(truth)
        out["estimators"][est.name] = rec
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session")
    p.add_argument("--p0", type=float, nargs=3, default=None, help="initial estimate (default: truth + [0.2, 0.15, -0.1])")
    p.add_argument("--truth", type=float, nargs=3, default=None)
    p.add_argument("--tag-id", type=int, default=None)
    p.add_argument("--bearing-only", action="store_true")
    p.add_argument("--tol", type=float, default=0.01, help="convergence tolerance (m)")
    p.add_argument("--json", default=None, help="write the full result (incl. error curves) here")
    args = p.parse_args()

    s = Session.load(args.session if Path(args.session).is_absolute() else REPO_ROOT / args.session)
    print(s.summary())
    truth = None
    if args.truth is not None:
        truth = np.array(args.truth)
    elif s.truth.get("tags"):
        tid = args.tag_id if args.tag_id is not None else int(next(iter(s.truth["tags"])))
        truth = np.array(s.truth["tags"][str(tid)])
    p0 = np.array(args.p0) if args.p0 is not None else (truth + np.array([0.2, 0.15, -0.1]) if truth is not None else np.array([0.5, 0.0, 0.2]))
    res = evaluate(s, p0, truth, not args.bearing_only, args.tol, args.tag_id)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
