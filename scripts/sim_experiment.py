#!/usr/bin/env python3
"""Simulated localization experiments: static vs scripted camera motion x three estimators.

For each condition in configs/experiments.yaml the camera path is produced by the
same code the supervisor runs (trajectory sampler -> safety filter -> forward
kinematics), then the synthetic camera observes the tag with pixel noise and the
estimators run from a perturbed initial estimate, repeated over seeds. Ground
truth is exact. Optionally (--sessions) one real supervisor session per condition
is recorded too, so `arm_replay.py` / the MuJoCo viewer can show the motion.

    python scripts/sim_experiment.py                 # fast kinematic Monte Carlo + plots
    python scripts/sim_experiment.py --sessions      # also record one supervisor session per condition
    python scripts/sim_experiment.py --seeds 5 --conditions static lateral

Outputs in data/sim_results/<timestamp>/: results.json, results.md, camera_paths.png, convergence.png
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eih.arm_modes import N_ARM, Trajectory  # noqa: E402
from eih.tags import quad_centre  # noqa: E402
from eih.arm_safety import ForwardKinematics, SafetyFilter, SafetyLimits  # noqa: E402
from eih.camera import Intrinsics  # noqa: E402
from eih.config import load_config  # noqa: E402
from eih.estimators import EKF, LeastSquaresObserver, Measurement, NonlinearObserver  # noqa: E402
from eih.frames import compose, rpy_to_matrix  # noqa: E402
from eih.sim_camera import SyntheticCamera, Tag, range_sigma  # noqa: E402
from eih.gaze import CameraJacobian, GazeController, GazeGains  # noqa: E402
from eih.estimators import EKFNoise  # noqa: E402

ESTIMATORS = ("observer", "ls_observer", "ekf")


# ----------------------------------------------------------------------------- kinematic path

class KinematicArm:
    """Camera pose from joint angles with the supervisor's FK, safety filter and camera transform."""

    def __init__(self, arm_cfg: dict[str, Any], sup_cfg: dict[str, Any]) -> None:
        from arm_supervisor import build_sim_robot

        self.robot = build_sim_robot(arm_cfg, None)
        self.fk = ForwardKinematics(self.robot.xml_path, str(sup_cfg["safety"].get("ee_site", "grasp_site")))
        self.safety = SafetyFilter(SafetyLimits.from_config(sup_cfg["safety"], self.fk.joint_lo, self.fk.joint_hi), self.fk)
        cam = sup_cfg["camera"]
        self.body = str(cam.get("body", "gripper"))
        self.t_cam = np.asarray(cam["t_body_cam"], float)
        self.R_cam = rpy_to_matrix(*[float(v) for v in cam["rpy_body_cam"]])
        self.jac = CameraJacobian(self.fk, self.body, self.t_cam, self.R_cam)

    def active_path(self, q0: np.ndarray, duration_s: float, rate: float, tag: Tag, intr: Intrinsics, sigma_px: float,
                    gains: GazeGains, seed: int) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray], dict[str, int], list]:
        """Closed loop: synthetic camera -> gaze controller -> velocity integration through the safety filter."""
        dt = 1.0 / rate
        q = np.asarray(q0, float).copy()
        self.safety.allow_pose(q)
        cam = SyntheticCamera(intr, sigma_px=sigma_px, seed=seed)
        ctrl = GazeController(self.jac, intr, gains)
        ts, qs, cps, cRs, obs_list = [], [], [], [], []
        counts: dict[str, int] = {}
        n = int(round(duration_s * rate)) + 1
        for k in range(n):
            t = k * dt
            c, R = self.camera_pose(q)
            obs = cam.observe(c, R, tag)
            px = None if obs is None else np.mean(obs["corners"], axis=0)
            qdot = ctrl.step(q, px, t, range_m=None if obs is None else float(np.linalg.norm(obs["t_cam"])))
            target = q.copy(); target[:N_ARM] += qdot * dt
            res = self.safety.apply(q, target, dt)
            for ev in res.events:
                counts[ev] = counts.get(ev, 0) + 1
            q = res.q_safe
            ts.append(t); qs.append(q.copy()); cps.append(c); cRs.append(R); obs_list.append(obs)
        return np.array(ts), qs, cps, cRs, counts, obs_list

    def camera_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pb, Rb = self.fk.body_pose(q, self.body)
        return compose(pb, Rb, self.t_cam, self.R_cam)

    def path(self, q0: np.ndarray, cond: dict[str, Any], rate: float) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray], dict[str, int]]:
        """Time stamps, joint vectors and camera poses for a condition, through the safety filter."""
        dt = 1.0 / rate
        q0 = np.asarray(q0, float)
        self.safety.allow_pose(q0)
        traj = Trajectory.load(REPO_ROOT / cond["trajectory"]) if cond["mode"] == "scripted" else None
        total = float(cond.get("duration_s", 0.0)) if traj is None else traj.total_s() + float(cond.get("hold_after_s", 0.0))
        n = int(round(total * rate)) + 1
        q_sent = q0.copy()
        ts, qs, cps, cRs = [], [], [], []
        counts: dict[str, int] = {}
        for k in range(n):
            t = k * dt
            target = q0.copy()
            if traj is not None:
                target[:N_ARM] = traj.sample(q0, t)
            res = self.safety.apply(q_sent, target, dt)
            for ev in res.events:
                counts[ev] = counts.get(ev, 0) + 1
            q_sent = res.q_safe
            c, R = self.camera_pose(q_sent)
            ts.append(t); qs.append(q_sent.copy()); cps.append(c); cRs.append(R)
        return np.array(ts), qs, cps, cRs, counts

    def close(self) -> None:
        self.robot.close()


# ----------------------------------------------------------------------------- one trial

def run_trial(ts, cps, cRs, tag: Tag, intr: Intrinsics, sigma_px: float, p0: np.ndarray, use_range: bool, seed: int,
              e0: float = 0.25, obs_list: list | None = None) -> dict[str, np.ndarray]:
    cam = SyntheticCamera(intr, sigma_px=sigma_px, seed=seed)
    dist0 = float(np.linalg.norm(tag.pos - cps[0]))
    noise = EKFNoise(sigma_px=sigma_px, sigma_range=range_sigma(dist0, sigma_px, intr.fx, tag.size_m), q_process=1e-6)
    ms: list[Measurement] = []
    for k, (t, c, R) in enumerate(zip(ts, cps, cRs)):
        obs = obs_list[k] if obs_list is not None else cam.observe(c, R, tag)
        if obs is None:
            continue
        centre = quad_centre(obs["corners"])
        rng = float(np.linalg.norm(obs["t_cam"])) if use_range else None
        ms.append(Measurement(t=float(t), cam_pos=c, cam_R=R, pixel=centre, range_m=rng))
    ests = {"observer": NonlinearObserver(p0, intr), "ls_observer": LeastSquaresObserver(p0, intr),
            "ekf": EKF(p0, intr, P0=e0**2, noise=noise)}                       # prior variance = squared initial error
    out: dict[str, np.ndarray] = {"t": np.array([m.t for m in ms])}
    for name, est in ests.items():
        out[name] = np.array([np.linalg.norm(est.update(m) - tag.pos) for m in ms])
    out["nees"] = np.array([ests["ekf"].nees(tag.pos)])
    out["visible"] = np.array([len(ms)])
    return out


def time_to_converge(t: np.ndarray, err: np.ndarray, tol: float) -> float | None:
    above = np.where(err > tol)[0]
    if len(above) == 0:
        return float(t[0]) if len(t) else None
    return None if above[-1] == len(err) - 1 else float(t[above[-1] + 1])


# ----------------------------------------------------------------------------- supervisor sessions (for viewing)

def record_session(cond_name: str, cond: dict[str, Any], start_pose: list[float], tag_pos: np.ndarray, tag: dict[str, Any], sigma_px: float) -> str | None:
    """Run the real simulated supervisor once for this condition so the motion can be replayed/viewed."""
    py = sys.executable
    sock = REPO_ROOT / "run" / "arm.sock"
    if sock.exists():
        sock.unlink()
    before = set(p.name for p in (REPO_ROOT / "data").glob("arm_*_sim"))
    proc = subprocess.Popen([py, str(REPO_ROOT / "scripts/arm_supervisor.py"), "--sim", "--no-ui", "--unlock", "scripted",
                             "--sim-start-pose", *[str(v) for v in start_pose], "--max-seconds", "120"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            if sock.exists():
                break
            time.sleep(0.2)
        from eih.arm_supervisor import send_command

        def call(**kw):
            kw["source"] = "client"
            return send_command(sock, kw)

        if cond["mode"] == "scripted":
            call(cmd="load", path=cond["trajectory"])
            call(cmd="set_mode", mode="scripted")
            total = Trajectory.load(REPO_ROOT / cond["trajectory"]).total_s() + float(cond.get("hold_after_s", 0.0))
        else:
            total = float(cond.get("duration_s", 0.0))
        time.sleep(total + 0.5)
        session = call(cmd="status").get("session_dir")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    if session:
        subprocess.run([py, str(REPO_ROOT / "scripts/sim_camera_from_session.py"), session, "--tag-pos", *[f"{v:.5f}" for v in tag_pos],
                        "--tag-id", str(tag["id"]), "--tag-size", str(tag["size_m"]), "--sigma-px", str(sigma_px)], check=False,
                       stdout=subprocess.DEVNULL)
    return session


# ----------------------------------------------------------------------------- plots

def plot_paths(out_dir: Path, paths: dict[str, list[np.ndarray]], tag_pos: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    for name, cps in paths.items():
        P = np.array(cps)
        ax.plot(P[:, 0], P[:, 1], P[:, 2], label=f"{name} ({np.ptp(P, axis=0).max() * 100:.0f} cm travel)")
    ax.scatter(*tag_pos, marker="*", s=160, c="k", label="tag")
    ax.scatter(0, 0, 0, marker="^", c="gray", label="arm base")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("Camera paths per condition (base frame)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "camera_paths.png", dpi=150); plt.close(fig)


def plot_convergence(out_dir: Path, curves: dict, conditions: list[str], tol: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(conditions), figsize=(4.2 * len(conditions), 6.5), sharey="row", squeeze=False)
    for col, cond in enumerate(conditions):
        for row, mode in enumerate(("range", "bearing")):
            ax = axes[row][col]
            for est in ESTIMATORS:
                runs = curves[cond][mode][est]
                if not runs:
                    continue
                n = min(len(r["err"]) for r in runs)
                E = np.array([r["err"][:n] for r in runs]) * 100
                t = runs[0]["t"][:n]
                med = np.median(E, axis=0)
                ax.plot(t, med, label=est)
                ax.fill_between(t, np.percentile(E, 25, axis=0), np.percentile(E, 75, axis=0), alpha=0.2)
            ax.axhline(tol * 100, color="k", ls=":", lw=0.8)
            ax.set_yscale("log"); ax.set_ylim(0.05, 60)
            ax.set_title(f"{cond}, {'bearing + range' if mode == 'range' else 'bearing only'}")
            ax.set_xlabel("time (s)")
            if col == 0:
                ax.set_ylabel("position error (cm), median + IQR")
            ax.grid(True, which="both", alpha=0.3)
            if row == 0 and col == 0:
                ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "convergence.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- main

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "experiments.yaml"))
    p.add_argument("--arm-config", default=str(REPO_ROOT / "configs" / "arm.yaml"))
    p.add_argument("--conditions", nargs="*", default=None)
    p.add_argument("--seeds", type=int, default=None)
    p.add_argument("--sessions", action="store_true", help="also record one supervisor session per condition")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    exp = load_config(args.config)
    sup_cfg = load_config(args.arm_config)
    arm_cfg = load_config().get("arm", {})
    rate = float(exp.get("tick_rate_hz", 50))
    seeds = args.seeds if args.seeds is not None else int(exp["estimation"]["seeds"])
    tol = float(exp["estimation"]["tol_m"])
    e0 = float(exp["estimation"]["initial_error_m"])
    sigma_px = float(exp["camera"]["sigma_px"])
    conditions = args.conditions or list(exp["conditions"].keys())
    out_dir = Path(args.out) if args.out else REPO_ROOT / "data" / "sim_results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    ci = sup_cfg["camera"]["intrinsics"]
    intr = Intrinsics(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"], width=int(ci["width"]), height=int(ci["height"]))
    arm = KinematicArm(arm_cfg, sup_cfg)
    q0 = np.asarray(exp["start_pose"], float)
    c0, R0 = arm.camera_pose(q0)
    tag_pos = c0 + R0[:, 2] * float(exp["tag"]["distance_m"])
    z = (c0 - tag_pos) / np.linalg.norm(c0 - tag_pos)                      # tag normal towards the start camera
    x = np.cross([0, 0, 1.0], z); x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    tag = Tag(int(exp["tag"]["id"]), tag_pos, np.column_stack([x, np.cross(z, x), z]), float(exp["tag"]["size_m"]))
    print(f"start camera {c0.round(3).tolist()} looking {R0[:, 2].round(2).tolist()}; tag at {tag_pos.round(3).tolist()}")

    rng = np.random.default_rng(12345)
    dirs = rng.normal(size=(seeds, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    results: dict[str, Any] = {"config": exp, "tag_pos": tag_pos.tolist(), "start_camera": c0.tolist(), "conditions": {}}
    curves: dict = {}
    paths: dict[str, list[np.ndarray]] = {}
    t_start = time.time()
    gains = GazeGains(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in exp.get("gaze", {}).items()})
    for cond in conditions:
        cdef = exp["conditions"][cond]
        active = cdef["mode"] == "active"
        if active:
            ts, qs, cps, cRs, counts, obs0 = arm.active_path(q0, float(cdef["duration_s"]), rate, tag, intr, sigma_px, gains, seed=0)
        else:
            ts, qs, cps, cRs, counts = arm.path(q0, cdef, rate)
        paths[cond] = cps
        P = np.array(cps)
        axis = R0[:, 2]
        along = np.ptp(P @ axis); perp = np.ptp(P - np.outer(P @ axis, axis), axis=0).max()
        print(f"[{cond}] {ts[-1]:.1f} s, camera travel along axis {along * 100:.1f} cm, across {perp * 100:.1f} cm, safety {counts or 'none'}")
        curves[cond] = {"range": {e: [] for e in ESTIMATORS}, "bearing": {e: [] for e in ESTIMATORS}}
        summary: dict[str, Any] = {"duration_s": float(ts[-1]), "travel_along_cm": along * 100, "travel_across_cm": perp * 100, "safety": counts}
        for mode, use_range in (("range", True), ("bearing", False)):
            stats = {e: {"final_mm": [], "t_conv": [], "nees": []} for e in ESTIMATORS}
            for s in range(seeds):
                p0 = tag_pos + e0 * dirs[s]
                cam_seed = 1000 * s + (0 if use_range else 7)
                if active:   # the path itself depends on the noisy detections: rerun the loop with this seed
                    ts_s, _, cps_s, cRs_s, _, obs_s = arm.active_path(q0, float(cdef["duration_s"]), rate, tag, intr, sigma_px, gains, seed=cam_seed)
                    r = run_trial(ts_s, cps_s, cRs_s, tag, intr, sigma_px, p0, use_range, seed=cam_seed, e0=e0, obs_list=obs_s)
                else:
                    r = run_trial(ts, cps, cRs, tag, intr, sigma_px, p0, use_range, seed=cam_seed, e0=e0)
                for e in ESTIMATORS:
                    curves[cond][mode][e].append({"t": r["t"], "err": r[e]})
                    stats[e]["final_mm"].append(float(r[e][-1] * 1000))
                    stats[e]["t_conv"].append(time_to_converge(r["t"], r[e], tol))
                stats["ekf"]["nees"].append(float(r["nees"][0]))
            summary[mode] = {}
            for e in ESTIMATORS:
                tc = [v for v in stats[e]["t_conv"] if v is not None]
                summary[mode][e] = {
                    "final_mm_median": float(np.median(stats[e]["final_mm"])),
                    "final_mm_p90": float(np.percentile(stats[e]["final_mm"], 90)),
                    "converged_frac": len(tc) / seeds,
                    "t_conv_median_s": float(np.median(tc)) if tc else None,
                    **({"nees_median": float(np.median(stats[e]["nees"]))} if e == "ekf" else {}),
                }
        results["conditions"][cond] = summary
        if args.sessions and not active:
            sess = record_session(cond, cdef, list(q0), tag_pos, exp["tag"], sigma_px)
            summary["session"] = sess
            print(f"[{cond}] supervisor session recorded: {sess}")

    plot_paths(out_dir, paths, tag_pos)
    plot_convergence(out_dir, curves, conditions, tol)
    # median error curve over seeds (on the first seed's time grid) per condition / measurement / estimator, for figures
    results["curves"] = {}
    for cond in conditions:
        results["curves"][cond] = {}
        for mode in ("range", "bearing"):
            results["curves"][cond][mode] = {}
            for e in ESTIMATORS:
                runs = curves[cond][mode][e]
                if not runs:
                    continue
                t = np.asarray(runs[0]["t"]); n = min(len(r["err"]) for r in runs)
                E = np.array([np.asarray(r["err"][:n]) for r in runs])
                results["curves"][cond][mode][e] = {"t": t[:n].round(3).tolist(), "median_m": np.median(E, axis=0).round(5).tolist(),
                                                    "p25_m": np.percentile(E, 25, axis=0).round(5).tolist(), "p75_m": np.percentile(E, 75, axis=0).round(5).tolist()}
    (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=float))
    lines = [f"# Simulated localization results ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"Start camera {np.round(c0, 3).tolist()} m, tag at {np.round(tag_pos, 3).tolist()} m, {exp['tag']['distance_m']} m ahead; "
             f"pixel noise {sigma_px} px; initial error {e0 * 100:.0f} cm in {seeds} random directions; tolerance {tol * 100:.0f} cm.", "",
             "| condition | travel across / along axis | measurement | estimator | final error median (p90) | converged | time to converge (median) | EKF NEES |",
             "|---|---|---|---|---|---|---|---|"]
    for cond in conditions:
        sm = results["conditions"][cond]
        for mode in ("range", "bearing"):
            for e in ESTIMATORS:
                r = sm[mode][e]
                tc = "never" if r["t_conv_median_s"] is None else f"{r['t_conv_median_s']:.1f} s"
                lines.append(f"| {cond} | {sm['travel_across_cm']:.0f} / {sm['travel_along_cm']:.0f} cm | {'bearing+range' if mode == 'range' else 'bearing only'} | {e} | "
                             f"{r['final_mm_median']:.1f} mm ({r['final_mm_p90']:.1f}) | {r['converged_frac'] * 100:.0f}% | {tc} | {r.get('nees_median', ''):{'.1f' if e == 'ekf' else ''}} |")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    print(f"\nwrote {out_dir} in {time.time() - t_start:.0f} s")
    arm.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
