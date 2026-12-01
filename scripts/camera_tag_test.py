#!/usr/bin/env python3
"""Open the wrist ZED X Nano, detect AprilTags in the left image, print poses.

Runs on the Jetson only (needs pyzed). Does NOT touch the arm.

Examples (from the repo root, venv active):
    python scripts/camera_tag_test.py                 # lists cameras if no serial in config
    python scripts/camera_tag_test.py --serial 12345  # override config serial
    python scripts/camera_tag_test.py --rerun         # web viewer on port 9090 (+ gRPC 9876)
    python scripts/camera_tag_test.py --save 20       # save 20 annotated frames to data/
    python scripts/camera_tag_test.py --max-frames 300

Per detected tag it prints: tag ID, translation (x, y, z) of the tag centre in
the left-camera frame in metres, and the detector latency for that frame.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# Allow running as `python scripts/camera_tag_test.py` without installing eih.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eih.camera import Frame, ZedCamera, argus_daemon_age_s, camera_session_already_used, check_device_access, list_cameras, rtcpu_fault_count  # noqa: E402
from eih.config import data_dir, load_config  # noqa: E402
from eih.tags import TagDetection, TagDetector, draw_detections, to_gray  # noqa: E402


def jetson_stamp() -> str:
    """Local wall-clock timestamp of the machine running this script (the Jetson)."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    p.add_argument("--serial", type=int, default=None, help="camera serial (overrides config)")
    p.add_argument("--tag-size", type=float, default=None, help="tag size in metres (overrides config)")
    p.add_argument("--quad-decimate", type=float, default=None, help="detector quad_decimate (overrides config)")
    p.add_argument("--min-daemon-age", type=float, default=60.0, help="wait until nvargus-daemon is this old (s)")
    p.add_argument("--rerun", action="store_true", help="serve a rerun web viewer")
    p.add_argument("--save", type=int, default=0, metavar="N", help="save N annotated frames to data/")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = until Ctrl-C)")
    p.add_argument("--print-every", type=int, default=1, help="print detections every k-th frame")
    p.add_argument("--list", action="store_true", help="list connected cameras and exit")
    p.add_argument("--force-open", action="store_true", help="open even if a camera session already ran on this boot")
    return p.parse_args()


def print_camera_list() -> None:
    cams = list_cameras()
    if not cams:
        print("No ZED cameras detected.")
        return
    print("Connected ZED cameras:")
    for c in cams:
        print(f"  id={c['id']}  serial={c['serial']}  model={c['model']}  state={c['state']}  path={c['path']}")
    print("Put the ZED X Nano's serial into configs/default.yaml (camera.serial) or pass --serial.")


class RerunSink:
    """Logs frames and detections to a rerun web viewer."""

    def __init__(self, web_port: int, grpc_port: int, jpeg_quality: int) -> None:
        import rerun as rr

        self.rr = rr
        self.jpeg_quality = int(jpeg_quality)
        rr.init("eih_camera_tag_test")
        uri = rr.serve_grpc(grpc_port=int(grpc_port))
        rr.serve_web_viewer(web_port=int(web_port), open_browser=False, connect_to=uri)
        viewer = f"http://localhost:{web_port}/?url={urllib.parse.quote(uri, safe='')}"
        print(f"[rerun] gRPC server: {uri}")
        print(f"[rerun] forward ports {web_port} and {grpc_port} over SSH, then open:\n        {viewer}")

    def log(self, frame: Frame, dets: list[TagDetection], latency_s: float) -> None:
        rr = self.rr
        rr.set_time("frame", sequence=frame.index)
        rr.set_time("image_time", timestamp=np.datetime64(frame.image_ts_ns, "ns"))
        rr.log("camera/image", rr.Image(frame.image_bgr, color_model="BGR").compress(jpeg_quality=self.jpeg_quality))
        if dets:
            strips = [np.vstack([d.corners, d.corners[:1]]) for d in dets]
            rr.log("camera/image/tags", rr.LineStrips2D(strips, labels=[f"id {d.tag_id}" for d in dets], colors=[[0, 255, 0]]))
            rr.log("camera/image/centers", rr.Points2D([d.center for d in dets], radii=4.0, colors=[[255, 0, 0]]))
        else:
            rr.log("camera/image/tags", rr.Clear(recursive=False))
            rr.log("camera/image/centers", rr.Clear(recursive=False))
        rr.log("detector/latency_ms", rr.Scalars([latency_s * 1e3]))
        for d in dets:
            if d.t_cam is not None:
                for axis, v in zip("xyz", d.t_cam):
                    rr.log(f"tags/{d.tag_id}/t_cam/{axis}", rr.Scalars([float(v)]))


class FrameSaver:
    """Saves annotated PNGs and a JSONL of detections under data/."""

    def __init__(self, root: Path, n: int) -> None:
        import cv2

        self.cv2 = cv2
        self.remaining = int(n)
        self.dir = root / f"tagtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = (self.dir / "detections.jsonl").open("w", encoding="utf-8")
        print(f"[save] writing {n} frames to {self.dir}")

    def save(self, frame: Frame, dets: list[TagDetection], latency_s: float) -> None:
        if self.remaining <= 0:
            return
        img = draw_detections(frame.image_bgr, dets)
        name = f"frame_{frame.index:05d}.png"
        self.cv2.imwrite(str(self.dir / name), img)
        rec: dict[str, Any] = {
            "jetson_time": jetson_stamp(),
            "frame": frame.index,
            "image_ts_ns": frame.image_ts_ns,
            "host_ts_ns": frame.host_ts_ns,
            "latency_ms": latency_s * 1e3,
            "file": name,
            "tags": [
                {
                    "id": d.tag_id,
                    "t_cam_m": d.t_cam.tolist() if d.t_cam is not None else None,
                    "corners_px": d.corners.tolist(),
                    "decision_margin": d.decision_margin,
                    "hamming": d.hamming,
                    "pose_err": d.pose_err,
                }
                for d in dets
            ],
        }
        self.jsonl.write(json.dumps(rec) + "\n")
        self.remaining -= 1
        if self.remaining == 0:
            self.jsonl.close()
            print(f"[save] done: {self.dir}")

    def close(self) -> None:
        if not self.jsonl.closed:
            self.jsonl.close()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    cam_cfg = cfg.get("camera", {})
    tags_cfg = cfg.get("tags", {})
    rr_cfg = cfg.get("rerun", {})

    serial = args.serial if args.serial is not None else cam_cfg.get("serial")
    if args.list or serial is None:
        if serial is None and not args.list:
            print("No camera serial configured (camera.serial is null).")
        print_camera_list()
        return 0

    tag_size = args.tag_size if args.tag_size is not None else float(tags_cfg.get("size_m", 0.0) or 0.0)
    if tag_size <= 0:
        print("[warn] tags.size_m is not set: tag IDs and pixel corners only, no 3D translation.")

    if args.quad_decimate is not None:
        tags_cfg = {**tags_cfg, "quad_decimate": args.quad_decimate}
    detector = TagDetector.from_config(tags_cfg)
    print(f"[detector] family={tags_cfg.get('family')} quad_decimate={tags_cfg.get('quad_decimate')} nthreads={tags_cfg.get('nthreads')}")
    sink = RerunSink(rr_cfg.get("web_port", 9090), rr_cfg.get("grpc_port", 9876), rr_cfg.get("jpeg_quality", 80)) if args.rerun else None
    saver = FrameSaver(data_dir(cfg), args.save) if args.save > 0 else None

    age = argus_daemon_age_s()
    if age is None:
        print("[error] nvargus-daemon is not running; the GMSL2 cameras cannot be opened.")
        return 2
    if age < args.min_daemon_age:
        wait = args.min_daemon_age - age
        print(f"[wait] nvargus-daemon restarted {age:.0f}s ago; waiting {wait:.0f}s before opening (see SETUP.md)")
        time.sleep(wait)

    problems = check_device_access()
    faults = rtcpu_fault_count()
    if faults:
        problems.append(f"camera coprocessor (RTCPU) has {faults} fault lines in this boot's kernel log: reboot the Jetson before opening a camera again")
    used = camera_session_already_used(args.force_open)
    if used:
        problems.append(used)
    if problems:
        print("[error] device access problems; the SDK cannot open the camera until these are fixed:")
        for msg in problems:
            print(f"  - {msg}")
        return 2

    import os  # noqa: E402  (local: only needed for the hard exit below)

    try:
        _run_camera(args, cfg, cam_cfg, serial, tag_size, detector, sink, saver)
    except RuntimeError as e:
        # A failed sl.Camera.open() leaves an object whose deallocation segfaults at
        # interpreter exit (pyzed 5.5). Report, flush and leave without running finalizers.
        print(f"[error] {e}")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    return 0


def _run_camera(args: argparse.Namespace, cfg: dict[str, Any], cam_cfg: dict[str, Any], serial: int,
                tag_size: float, detector: TagDetector, sink: "RerunSink | None", saver: "FrameSaver | None") -> None:
    stop = False

    def _on_sigint(*_: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sigint)

    print(f"[{jetson_stamp()}] opening ZED serial={serial} {cam_cfg.get('resolution', 'HD1200')}@{cam_cfg.get('fps', 30)}fps ...")
    with ZedCamera(
        serial=int(serial),
        resolution=str(cam_cfg.get("resolution", "HD1200")),
        fps=int(cam_cfg.get("fps", 30)),
        depth_mode=str(cam_cfg.get("depth_mode", "NONE")),
        sdk_verbose=bool(cam_cfg.get("sdk_verbose", False)),
    ) as cam:
        print(f"[{jetson_stamp()}] {cam.describe()}")
        assert cam.intrinsics is not None
        n_grab = 0
        n_fail = 0
        image_ts: list[int] = []
        latencies: list[float] = []
        t_start = time.perf_counter()
        while not stop:
            frame = cam.grab()
            if frame is None:
                n_fail += 1
                if n_fail % 30 == 1:
                    print(f"[{jetson_stamp()}] grab() returned no frame ({n_fail} so far)")
                continue
            n_grab += 1
            dets, latency = detector.detect(to_gray(frame.image_bgr), cam.intrinsics, tag_size)
            image_ts.append(frame.image_ts_ns)
            latencies.append(latency)

            if args.print_every > 0 and frame.index % args.print_every == 0:
                age_ms = (frame.host_ts_ns - frame.image_ts_ns) / 1e6
                head = f"[{jetson_stamp()}] frame {frame.index:5d} img_ts={frame.image_ts_ns} age={age_ms:6.1f}ms detect={latency * 1e3:5.1f}ms"
                if not dets:
                    print(f"{head} tags: none")
                for d in dets:
                    if d.t_cam is not None:
                        x, y, z = d.t_cam
                        print(f"{head} tag {d.tag_id:3d} t_cam=({x:+.4f}, {y:+.4f}, {z:+.4f}) m margin={d.decision_margin:.0f}")
                    else:
                        print(f"{head} tag {d.tag_id:3d} center_px=({d.center[0]:.1f}, {d.center[1]:.1f}) margin={d.decision_margin:.0f}")

            if sink is not None:
                sink.log(frame, dets, latency)
            if saver is not None:
                saver.save(frame, dets, latency)
            if args.max_frames and n_grab >= args.max_frames:
                break

        elapsed = time.perf_counter() - t_start
        print(f"[{jetson_stamp()}] stopped: {n_grab} frames in {elapsed:.1f}s ({n_grab / max(elapsed, 1e-9):.1f} fps), {n_fail} failed grabs")
        if len(image_ts) > 2:
            dts = np.diff(np.asarray(image_ts, dtype=np.int64)) / 1e6
            lat = np.asarray(latencies) * 1e3
            print(
                f"[stats] image-timestamp interval between processed frames: median {np.median(dts):.1f} ms, "
                f"min {dts.min():.1f} ms, max {dts.max():.1f} ms; camera period at {cam.fps:g} fps = {1000 / cam.fps:.1f} ms"
            )
            print(f"[stats] detector latency: median {np.median(lat):.1f} ms, max {lat.max():.1f} ms")

    if saver is not None:
        saver.close()
    if sink is not None:
        print("[rerun] camera closed; press Ctrl-C again to stop the viewer server.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    sys.exit(main())
