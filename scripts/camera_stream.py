#!/usr/bin/env python3
"""Camera stream: ZED X Nano frames -> AprilTag detections -> session log (+ rerun), alongside the arm supervisor.

Runs as its own process; it never touches the arm. If the supervisor is running it
joins its session folder and its rerun recording (same timeline); otherwise it
logs to data/cam_<timestamp>/ and can serve its own rerun viewer.

    python scripts/camera_stream.py                      # ZED, log only
    python scripts/camera_stream.py --rerun              # + rerun (joins the supervisor's viewer if it has one)
    python scripts/camera_stream.py --source fake --rerun --max-frames 300   # laptop test, synthetic tag

Per frame it writes one JSON line to camera.jsonl: Jetson time, ZED image timestamp,
host receive time, detector latency, and per tag id, translation (m) and rotation
(quaternion xyzw) in the optical frame, pixel corners and decision margin.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eih.camera import Frame, Intrinsics, capture_preflight  # noqa: E402
from eih.config import data_dir, load_config  # noqa: E402
from eih.frames import matrix_to_quat_xyzw  # noqa: E402
from eih.tags import TagDetection, TagDetector, depth_at_tag, draw_detections, to_gray  # noqa: E402


def jetson_stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


# ---------------------------------------------------------------------------- sources

class FakeCamera:
    """Synthetic 30 fps source: a tag36h11 moving sinusoidally in front of a pinhole camera."""

    def __init__(self, tag_id: int = 7, tag_size_m: float = 0.08, width: int = 1280, height: int = 800, fps: int = 30) -> None:
        import cv2

        self.cv2 = cv2
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.tag = cv2.aruco.generateImageMarker(d, tag_id, 300)
        self.tag_size_m = tag_size_m
        self.fps = fps
        self.intrinsics = Intrinsics(fx=900.0, fy=900.0, cx=width / 2, cy=height / 2, width=width, height=height)
        self.serial, self.model = 0, "FAKE"
        self._i = 0
        self._t0 = time.monotonic()

    def open(self) -> "FakeCamera":
        return self

    def close(self) -> None:
        pass

    def grab(self) -> Frame | None:
        cv2 = self.cv2
        due = self._t0 + self._i / self.fps
        while time.monotonic() < due:
            time.sleep(0.001)
        t = self._i / self.fps
        z = 0.5 + 0.1 * np.sin(0.5 * t)                       # tag distance 0.4..0.6 m
        px = self.intrinsics.fx * self.tag_size_m / z         # tag edge in pixels
        cx = self.intrinsics.cx + 150 * np.sin(0.7 * t)
        cy = self.intrinsics.cy + 80 * np.cos(0.9 * t)
        img = np.full((self.intrinsics.height, self.intrinsics.width), 255, np.uint8)
        s = max(20, int(px))
        tag = cv2.resize(self.tag, (s, s), interpolation=cv2.INTER_NEAREST)
        x0, y0 = int(cx - s / 2), int(cy - s / 2)
        img[y0:y0 + s, x0:x0 + s] = tag
        self._i += 1
        ts = time.time_ns()
        return Frame(image_bgr=cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), image_ts_ns=ts - 40_000_000, host_ts_ns=ts, index=self._i - 1)


def open_source(args: argparse.Namespace, cam_cfg: dict[str, Any]) -> Any:
    if args.source == "fake":
        return FakeCamera(tag_size_m=args.tag_size or 0.08)
    from eih.camera import ZedCamera

    serial = args.serial if args.serial is not None else cam_cfg.get("serial")
    if serial is None:
        raise SystemExit("no camera serial configured (camera.serial) and no --serial given")
    return ZedCamera(serial=int(serial), resolution=str(cam_cfg.get("resolution", "HD1200")), fps=int(cam_cfg.get("fps", 30)),
                     depth_mode=str(cam_cfg.get("depth_mode", "NONE")), sdk_verbose=bool(cam_cfg.get("sdk_verbose", False)),
                     depth_min_m=float(cam_cfg.get("depth_min_m", 0.2))).open()


# ---------------------------------------------------------------------------- live detections

class DetectionPublisher:
    """Broadcasts each frame's record as one JSON datagram to whoever is bound at <path>.d (e.g. the gaze controller)."""

    def __init__(self, path: Path) -> None:
        import socket

        self.target = str(path) + ".d"
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def send(self, rec: dict[str, Any]) -> None:
        try:
            self.sock.sendto(json.dumps(rec).encode("utf-8"), self.target)
        except OSError:
            pass    # nobody listening


# ---------------------------------------------------------------------------- supervisor link

def supervisor_status(sock: Path) -> dict[str, Any] | None:
    if not sock.exists():
        return None
    try:
        from eih.arm_supervisor import send_command

        st = send_command(sock, {"cmd": "status", "source": "camera_stream"}, timeout=2.0)
        return st if st.get("ok") else None
    except Exception:
        return None


# ---------------------------------------------------------------------------- rerun

class CamRerun:
    """rerun sink; image encoding and logging run in a worker thread so they never delay a detection.

    The queue holds one item; a new frame replaces an unsent one (drop-oldest), so the
    viewer lags at most one frame and the capture loop is never blocked.
    """

    def __init__(self, intr: Intrinsics, rcfg: dict[str, Any], sup: dict[str, Any] | None) -> None:
        import queue
        import threading

        import rerun as rr

        self.rr = rr
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self.dropped = 0
        self._worker = threading.Thread(target=self._run, name="rerun_cam", daemon=True)
        self.scale = float(rcfg.get("image_scale", 0.5))
        self.every = int(rcfg.get("image_every", 2))
        self.jpeg = int(rcfg.get("jpeg_quality", 70))
        self.joined = False
        if sup and sup.get("rerun_uri") and sup.get("recording_id"):
            from eih.rerun_arm import connect_to_supervisor_recording

            connect_to_supervisor_recording(sup["rerun_uri"], sup["recording_id"])
            self.joined = True
            print(f"[rerun] joined the supervisor's recording at {sup['rerun_uri']}")
        else:
            from eih.rerun_arm import SHARED_RECORDING_ID

            rr.init("eih", recording_id=SHARED_RECORDING_ID)   # the supervisor joins this recording later
            uri = rr.serve_grpc(grpc_port=int(rcfg.get("grpc_port", 9876)), server_memory_limit=str(rcfg.get("server_memory_limit", "64MB")))
            rr.serve_web_viewer(web_port=int(rcfg.get("web_port", 9090)), open_browser=False, connect_to=uri)
            print(f"[rerun] serving; forward ports {rcfg.get('web_port', 9090)} and {rcfg.get('grpc_port', 9876)}, open "
                  f"http://localhost:{rcfg.get('web_port', 9090)}/?url={urllib.parse.quote(uri, safe='')}")
        rr.log("world/camera", rr.ViewCoordinates.RDF, static=True)
        rr.log("world/camera/image", rr.Pinhole(focal_length=[intr.fx * self.scale, intr.fy * self.scale],
                                                principal_point=[intr.cx * self.scale, intr.cy * self.scale],
                                                width=int(intr.width * self.scale), height=int(intr.height * self.scale),
                                                image_plane_distance=0.15), static=True)
        self._worker.start()

    def log(self, frame: Frame, dets: list[TagDetection], latency_s: float) -> None:
        """Hand the frame to the worker; never blocks the capture loop."""
        import queue

        item = (frame, dets, latency_s)
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(item)
            except queue.Full:
                self.dropped += 1

    def _run(self) -> None:
        while True:
            frame, dets, latency_s = self._q.get()
            try:
                self._log_now(frame, dets, latency_s)
            except Exception:
                pass

    def _log_now(self, frame: Frame, dets: list[TagDetection], latency_s: float) -> None:
        import cv2

        rr = self.rr
        rr.set_time("jetson_time", timestamp=np.datetime64(int(frame.host_ts_ns), "ns"))
        rr.set_time("image_time", timestamp=np.datetime64(int(frame.image_ts_ns), "ns"))
        s = self.scale
        if frame.index % self.every == 0:
            img = frame.image_bgr if s == 1.0 else cv2.resize(frame.image_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            rr.log("world/camera/image", rr.Image(img, color_model="BGR").compress(jpeg_quality=self.jpeg))
        if dets:
            rr.log("world/camera/image/tags", rr.LineStrips2D([np.vstack([d.corners, d.corners[:1]]) * s for d in dets],
                                                              labels=[f"id {d.tag_id}" for d in dets], colors=[[0, 255, 0]]))
            pts = [d.t_cam for d in dets if d.t_cam is not None]
            if pts:
                rr.log("world/camera/tags", rr.Points3D(pts, radii=0.01, colors=[[0, 255, 0]],
                                                        labels=[f"id {d.tag_id}" for d in dets if d.t_cam is not None]))
                for d in dets:
                    if d.t_cam is not None:
                        rr.log(f"tags/{d.tag_id}/z_m", rr.Scalars([float(d.t_cam[2])]))
        else:
            rr.log("world/camera/image/tags", rr.Clear(recursive=False))
            rr.log("world/camera/tags", rr.Clear(recursive=False))
        rr.log("camera/detect_ms", rr.Scalars([latency_s * 1e3]))
        rr.log("camera/age_ms", rr.Scalars([(frame.host_ts_ns - frame.image_ts_ns) / 1e6]))


# ---------------------------------------------------------------------------- main

def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(x, nd)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--arm-config", default=str(REPO_ROOT / "configs" / "arm.yaml"))
    p.add_argument("--source", choices=["zed", "fake"], default="zed")
    p.add_argument("--serial", type=int, default=None)
    p.add_argument("--tag-size", type=float, default=None, help="tag size in m (overrides config)")
    p.add_argument("--session", default=None, help="session directory to write into (default: supervisor's, else new)")
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--save-every", type=int, default=0, help="save every n-th annotated frame as PNG")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--print-every", type=int, default=30)
    p.add_argument("--publish", default="run/cam.sock", help="Unix datagram socket to publish detections on ('' = off)")
    p.add_argument("--force-open", action="store_true", help="open even if a camera session already ran on this boot")
    args = p.parse_args()

    cfg = load_config(args.config)
    sup_cfg = load_config(args.arm_config)
    cam_cfg, tags_cfg = cfg.get("camera", {}), cfg.get("tags", {})
    tag_size = args.tag_size if args.tag_size is not None else float(tags_cfg.get("size_m", 0.0) or 0.0)
    if tag_size <= 0:
        print("[warn] tags.size_m is 0: no 3D tag poses until the tag is measured (--tag-size)")

    sock = REPO_ROOT / str(sup_cfg.get("supervisor", {}).get("socket", "run/arm.sock"))
    sup = supervisor_status(sock)
    if args.session:
        session = Path(args.session)
    elif sup and sup.get("session_dir"):
        session = Path(sup["session_dir"])
        print(f"[session] joining the supervisor's session {session}")
    else:
        session = data_dir(cfg) / f"cam_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    session.mkdir(parents=True, exist_ok=True)

    if args.source == "zed":
        problems = capture_preflight(force=args.force_open)
        if problems:
            print("[error] not opening the camera:")
            for m in problems:
                print(f"  - {m}")
            return 2
    try:
        cam = open_source(args, cam_cfg)
    except RuntimeError as e:
        # a failed sl.Camera.open() leaves an object whose deallocation segfaults (pyzed 5.5)
        print(f"[error] {e}\n[hint] check: journalctl -k -b | grep -ciE 'IVC .*failed|RTCPU'  -> if > 0, reboot before retrying")
        sys.stdout.flush()

        os._exit(1)
    intr: Intrinsics = cam.intrinsics
    (session / "camera_info.json").write_text(json.dumps({
        "jetson_time": jetson_stamp(), "source": args.source, "serial": getattr(cam, "serial", None), "model": getattr(cam, "model", None),
        "intrinsics": {"fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy, "width": intr.width, "height": intr.height, "disto": list(intr.disto)},
        "tag_family": tags_cfg.get("family", "tag36h11"), "tag_size_m": tag_size, "quad_decimate": tags_cfg.get("quad_decimate"),
    }, indent=1))
    print(f"[{jetson_stamp()}] camera {getattr(cam, 'model', '?')} serial={getattr(cam, 'serial', '?')} {intr.width}x{intr.height} fx={intr.fx:.1f}; log: {session / 'camera.jsonl'}")

    detector = TagDetector.from_config(tags_cfg)
    sink = CamRerun(intr, sup_cfg.get("rerun", {}), sup) if args.rerun else None
    pub = DetectionPublisher(REPO_ROOT / args.publish) if args.publish else None
    stop = False
    reload_requested = False

    def _sig(*_: object) -> None:
        nonlocal stop
        stop = True

    def _reload(*_: object) -> None:
        nonlocal reload_requested
        reload_requested = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGUSR1, _reload)   # kill -USR1 <pid>: re-read configs/default.yaml (tag family, size, detector)
    pid_file = REPO_ROOT / "run" / "cam.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(os.getpid()))
    print(f"[config] tag family {tags_cfg.get('family')} size {tag_size} m; reload the config without reopening the camera with: "
          f"kill -USR1 $(cat run/cam.pid)   (pid {os.getpid()}; never pkill/pgrep -f: the tmux shell wrapper matches too and dies)")

    n = n_fail = 0
    lat: list[float] = []
    try:
        with (session / "camera.jsonl").open("a", encoding="utf-8") as f:
            while not stop:
                if reload_requested:
                    reload_requested = False
                    try:
                        new_cfg = load_config(args.config)
                        tags_cfg = new_cfg.get("tags", {})
                        detector = TagDetector.from_config(tags_cfg)
                        tag_size = args.tag_size if args.tag_size is not None else float(tags_cfg.get("size_m", 0.0) or 0.0)
                        print(f"[{jetson_stamp()}] [config] reloaded: family {tags_cfg.get('family')} size {tag_size} m decimate {tags_cfg.get('quad_decimate')}")
                    except Exception as e:
                        print(f"[{jetson_stamp()}] [config] reload failed: {e}")
                frame = cam.grab()
                if frame is None:
                    n_fail += 1
                    continue
                n += 1
                dets, latency = detector.detect(to_gray(frame.image_bgr), intr, tag_size)
                lat.append(latency)
                rec = {
                    "jetson_time": jetson_stamp(), "frame": frame.index, "image_ts_ns": frame.image_ts_ns, "host_ts_ns": frame.host_ts_ns,
                    "latency_ms": round(latency * 1e3, 2),
                    "tags": [{
                        "id": d.tag_id, "t_cam": None if d.t_cam is None else d.t_cam.round(5).tolist(),
                        "q_cam_xyzw": None if d.R_cam is None else matrix_to_quat_xyzw(d.R_cam).round(6).tolist(),
                        "corners": d.corners.round(2).tolist(), "margin": round(d.decision_margin, 1), "pose_err": d.pose_err,
                        "depth_z_m": _r(depth_at_tag(frame.depth, d.corners)),   # stereo ground truth for t_cam[2]; None without depth
                    } for d in dets],
                }
                f.write(json.dumps(rec) + "\n")
                if n % 30 == 0:
                    f.flush()
                if pub is not None:
                    pub.send(rec)
                if sink is not None:
                    sink.log(frame, dets, latency)
                if args.save_every and frame.index % args.save_every == 0:
                    import cv2

                    cv2.imwrite(str(session / f"cam_frame_{frame.index:06d}.png"), draw_detections(frame.image_bgr, dets))
                if args.print_every and n % args.print_every == 0:
                    tag_txt = " ".join(f"id{t['id']}" + (f"@{t['t_cam'][2]:.3f}m" if t["t_cam"] else "") + (f"/stereo{t['depth_z_m']:.3f}m" if t["depth_z_m"] else "")
                                       for t in rec["tags"]) or "none"
                    print(f"[{jetson_stamp()}] frame {frame.index:6d} age {(frame.host_ts_ns - frame.image_ts_ns) / 1e6:5.1f}ms detect {latency * 1e3:5.1f}ms tags: {tag_txt}")
                if args.max_frames and n >= args.max_frames:
                    break
    finally:
        cam.close()
        if lat:
            extra = f", rerun frames dropped {sink.dropped}" if sink is not None else ""
            print(f"[{jetson_stamp()}] stopped: {n} frames, {n_fail} failed grabs, detect median {np.median(lat) * 1e3:.1f} ms{extra}; log {session / 'camera.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
