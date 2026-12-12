#!/usr/bin/env python3
"""Render a video of the four simulated motion conditions (no hardware involved).

Simulation only: builds the kinematic arm on i2rt's MuJoCo model, never opens the
CAN bus and never commands a robot. For each condition (static, radial, scripted
lateral, active) the camera path comes from the same trajectory/safety/FK code as
scripts/sim_experiment.py, the least-squares observer runs bearing-only along it,
and MuJoCo renders a third-person view of the arm with the wrist camera's own view
as picture-in-picture.

    python scripts/render_video.py                 # writes data/render_video/sim_conditions.mp4
    python scripts/render_video.py --dump-frames   # also saves one PNG per segment for inspection

Output: 1280x720, 30 fps, H.264; four segments of --segment-s seconds each with a
1 s title card before each.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eih.camera import Intrinsics  # noqa: E402
from eih.config import load_config  # noqa: E402
from eih.gaze import GazeGains  # noqa: E402
from eih.sim_camera import Tag  # noqa: E402

WIDTH, HEIGHT = 1280, 720
FPS = 30
TICK_RATE = 50.0
INSET_W, INSET_H = 320, 200
TITLE_S = 2.0
SCRIPTED_SCALE = 0.8    # trim the scripted sweep so the tag never leaves the wrist image

CONDITIONS: list[tuple[str, str, str]] = [
    # (key in experiments.yaml, display name, one-line description)
    ("static", "static", "the camera holds still"),
    ("radial", "radial", "the camera moves along the line of sight"),
    ("lateral", "scripted lateral", "the camera sweeps blindly across the line of sight"),
    ("active", "active", "gaze control keeps the tag centred while sweeping"),
]


def look_at(pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Optical rotation (z forward, y down) for a camera at pos looking at target, image up = world up."""
    z = target - pos
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def segment_paths(arm: Any, exp: dict[str, Any], intr: Intrinsics, seg_s: float, seed: int
                  ) -> dict[str, dict[str, Any]]:
    """Joint vectors, camera poses and the bearing-only LS error curve for every condition, seg_s long."""
    from sim_experiment import run_trial

    q0 = np.asarray(exp["start_pose"], float)
    c0, R0 = arm.camera_pose(q0)
    tag_pos = c0 + R0[:, 2] * float(exp["tag"]["distance_m"])
    tag_pos[2] = max(tag_pos[2], 0.13)                     # keep the tag above the rendered table (the
    z = (c0 - tag_pos) / np.linalg.norm(c0 - tag_pos)      # synthetic-camera experiments have no table)
    x = np.cross([0, 0, 1.0], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    tag = Tag(int(exp["tag"]["id"]), tag_pos, np.column_stack([x, np.cross(z, x), z]), float(exp["tag"]["size_m"]))

    sigma_px = float(exp["camera"]["sigma_px"])
    e0 = float(exp["estimation"]["initial_error_m"])
    rng = np.random.default_rng(12345)                     # same perturbation directions as sim_experiment.py
    p0 = tag_pos + e0 * (lambda d: d / np.linalg.norm(d))(rng.normal(size=3))
    gains = replace(GazeGains(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in exp.get("gaze", {}).items()}),
                    amplitude_m=0.12)                      # the 12 cm sweep of the bench experiments
    # gaze-only pre-roll: start every segment with the tag centred in the image
    _, qs0, _, _, _, _ = arm.active_path(q0, 3.0, TICK_RATE, tag, intr, sigma_px, replace(gains, amplitude_m=0.0), seed=seed)
    q0 = qs0[-1]
    n_seg = int(round(seg_s * TICK_RATE)) + 1

    out: dict[str, dict[str, Any]] = {}
    for key, name, desc in CONDITIONS:
        cdef = dict(exp["conditions"][key])
        obs_list = None
        if cdef["mode"] == "active":
            cdef["duration_s"] = seg_s
            ts, qs, cps, cRs, _, obs_list = arm.active_path(q0, seg_s, TICK_RATE, tag, intr, sigma_px, gains, seed=seed)
        elif cdef["mode"] == "hold":
            cdef["duration_s"] = seg_s
            ts, qs, cps, cRs, _ = arm.path(q0, cdef, TICK_RATE)
        else:                                              # scripted: loop the periodic sweep to fill the segment
            cdef["hold_after_s"] = 0.0
            if key == "lateral":                           # trimmed copy of the trajectory, video only
                import yaml
                traj = load_config(str(REPO_ROOT / cdef["trajectory"]))
                for wp in traj["waypoints"]:
                    wp["dq"] = [SCRIPTED_SCALE * v for v in wp["dq"]]
                scaled = REPO_ROOT / "data" / "render_video" / "sweep_scaled.yaml"
                scaled.parent.mkdir(parents=True, exist_ok=True)
                scaled.write_text(yaml.safe_dump(traj))
                cdef["trajectory"] = str(scaled)
            ts, qs, cps, cRs, _ = arm.path(q0, cdef, TICK_RATE)
            period = len(ts) - 1                           # the trajectory ends where it starts
            idx = [min(k % period, period) for k in range(n_seg)]
            qs = [qs[i] for i in idx]
            cps = [cps[i] for i in idx]
            cRs = [cRs[i] for i in idx]
            ts = np.arange(n_seg) / TICK_RATE
        qs, cps, cRs = qs[:n_seg], cps[:n_seg], cRs[:n_seg]
        ts = np.asarray(ts)[:n_seg]
        trial = run_trial(ts, cps, cRs, tag, intr, sigma_px, p0, use_range=False, seed=seed, e0=e0, obs_list=obs_list)
        out[key] = {"name": name, "desc": desc, "ts": ts, "qs": qs, "cps": cps, "cRs": cRs,
                    "err_t": trial["t"], "err_mm": trial["ls_observer"] * 1e3}
        print(f"[{key}] {ts[-1]:.1f} s, final bearing-only error {out[key]['err_mm'][-1]:.0f} mm")
    out["_tag"] = {"tag": tag, "tag_pos": tag_pos, "c0": c0}
    return out


def put_text(img: np.ndarray, text: str, org: tuple[int, int], scale: float, thick: int = 1) -> None:
    import cv2

    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, (245, 245, 245), thick, cv2.LINE_AA)


def title_card(index: int, name: str, desc: str) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), 24, np.uint8)
    put_text(frame, f"{index}/4  {name}", (WIDTH // 2 - 11 * len(f"{index}/4  {name}"), HEIGHT // 2 - 20), 1.4, 2)
    put_text(frame, desc, (WIDTH // 2 - 8 * len(desc), HEIGHT // 2 + 40), 0.8)
    return frame


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(REPO_ROOT / "data" / "render_video" / "sim_conditions.mp4"))
    p.add_argument("--segment-s", type=float, default=15.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dump-frames", action="store_true", help="save one PNG per segment next to the video")
    args = p.parse_args()

    import cv2
    import imageio_ffmpeg
    import mujoco

    from eih.render_camera import RenderedCamera, build_scene_xml
    from sim_experiment import KinematicArm

    sup_cfg = load_config(str(REPO_ROOT / "configs" / "arm.yaml"))
    exp = load_config(str(REPO_ROOT / "configs" / "experiments.yaml"))
    arm_cfg = load_config().get("arm", {})
    ci = sup_cfg["camera"]["intrinsics"]
    intr = Intrinsics(fx=ci["fx"], fy=ci["fy"], cx=ci["cx"], cy=ci["cy"], width=int(ci["width"]), height=int(ci["height"]))

    arm = KinematicArm(arm_cfg, sup_cfg)
    segs = segment_paths(arm, exp, intr, args.segment_s, args.seed)
    tag: Tag = segs["_tag"]["tag"]
    tag_pos: np.ndarray = segs["_tag"]["tag_pos"]

    # Main (third-person) view: the RenderedCamera scene rendered from a fixed overview pose.
    xml_main = build_scene_xml(arm.robot.xml_path, tag, WIDTH, HEIGHT)
    model = mujoco.MjModel.from_xml_path(xml_main)
    data = mujoco.MjData(model)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "render_cam")
    model.cam_fovy[cam_id] = 45.0
    mocap_id = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "render_cam_body")])
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    lookat = 0.5 * (np.array([0.0, 0.0, 0.25]) + tag_pos)          # between arm and tag
    view_pos = lookat + np.array([-0.45, -1.35, 0.75])
    view_R = look_at(view_pos, lookat) @ np.diag([1.0, -1.0, -1.0])  # optical -> MuJoCo convention
    from eih.frames import matrix_to_quat_xyzw
    qv = matrix_to_quat_xyzw(view_R)
    data.mocap_pos[mocap_id] = view_pos
    data.mocap_quat[mocap_id] = [qv[3], qv[0], qv[1], qv[2]]

    # Wrist view: the real intrinsics scaled down to the inset size.
    s = INSET_W / intr.width
    intr_inset = Intrinsics(fx=intr.fx * s, fy=intr.fy * s, cx=intr.cx * s, cy=intr.cy * s, width=INSET_W, height=INSET_H)
    wrist = RenderedCamera(arm.robot.xml_path, tag, intr_inset)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(out_path), (WIDTH, HEIGHT), fps=FPS, codec="libx264", quality=8)
    writer.send(None)

    n_frames = int(round(args.segment_s * FPS))
    for si, (key, name, desc) in enumerate(CONDITIONS, start=1):
        seg = segs[key]
        card = title_card(si, name, desc)
        for _ in range(int(TITLE_S * FPS)):
            writer.send(np.ascontiguousarray(card))
        for fi in range(n_frames):
            t = fi / FPS
            k = min(int(round(t * TICK_RATE)), len(seg["qs"]) - 1)
            q = seg["qs"][k].copy()
            q[6:] = 0.0                                     # fingers closed: qpos beyond the arm joints is gripper travel
            # third-person view with the true target marked
            data.qpos[:min(len(q), model.nq)] = q[:min(len(q), model.nq)]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="render_cam")
            scn = renderer.scene
            if scn.ngeom < scn.maxgeom:                     # red sphere at the true target position
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([0.012, 0, 0]), tag_pos + tag.R[:, 2] * 0.02,
                                    np.eye(3).flatten(), np.array([0.9, 0.15, 0.1, 0.9], np.float32))
                scn.ngeom += 1
            frame = renderer.render().copy()
            # wrist-camera picture-in-picture
            wrist.set_arm(q)
            gray = wrist.render(seg["cps"][k], seg["cRs"][k])
            inset = np.repeat(gray[:, :, None], 3, axis=2)
            x0, y0 = WIDTH - INSET_W - 16, 16
            frame[y0 - 2:y0 + INSET_H + 2, x0 - 2:x0 + INSET_W + 2] = 255
            frame[y0:y0 + INSET_H, x0:x0 + INSET_W] = inset
            put_text(frame, "wrist camera", (x0, y0 + INSET_H + 24), 0.6)
            # overlay: condition, clock, live bearing-only error of the LS observer
            err = float(np.interp(t, seg["err_t"], seg["err_mm"]))
            put_text(frame, f"{si}/4  {name}", (20, 42), 1.0, 2)
            put_text(frame, f"t = {t:4.1f} s", (20, 80), 0.7)
            put_text(frame, f"bearing-only error: {err:3.0f} mm", (20, 116), 0.7)
            writer.send(np.ascontiguousarray(frame))
            if args.dump_frames and fi in (0, n_frames - 1):
                cv2.imwrite(str(out_path.parent / f"frame_{key}_{fi:04d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"[{key}] segment rendered")

    writer.close()
    wrist.close()
    arm.close()
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
