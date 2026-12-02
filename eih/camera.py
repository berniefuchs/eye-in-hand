"""ZED camera access through pyzed: left image, image timestamp, intrinsics.

pyzed (ZED SDK 5.5 Python API) only exists on the Jetson, so it is imported
inside the functions that need it. Nothing here touches the arm.

API notes (ZED SDK 5.x Python docs, checked 2026-11-18):
  * InitParameters.set_from_serial_number(int) selects a camera by serial.
  * DEPTH_MODE.NONE and RuntimeParameters(enable_depth=False) give rectified
    images only, which is all the tag tests need.
  * get_camera_information().camera_configuration.calibration_parameters
    holds the intrinsics of the *rectified* images (left_cam.fx/fy/cx/cy).
  * get_timestamp(TIME_REFERENCE.IMAGE) is the UNIX-ns timestamp of the last
    grabbed image.
  * Mat.get_data() for VIEW.LEFT is a (H, W, 4) uint8 BGRA array. The docs do
    not state the channel order verbatim; `_to_bgr` checks the channel count
    and the first run should sanity-check colours in the saved frames.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics of the rectified left image (pixels)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    disto: tuple[float, ...] = ()

    @property
    def camera_params(self) -> tuple[float, float, float, float]:
        """(fx, fy, cx, cy) in the order pupil-apriltags expects."""
        return (self.fx, self.fy, self.cx, self.cy)

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=float
        )


@dataclass
class Frame:
    """One grabbed left image with its timestamps."""

    image_bgr: np.ndarray
    """(H, W, 3) uint8, BGR."""
    image_ts_ns: int
    """ZED image timestamp (UNIX nanoseconds, as reported by the SDK)."""
    host_ts_ns: int
    """Jetson wall clock (time.time_ns()) right after grab() returned."""
    index: int
    depth: np.ndarray | None = None
    """(H, W) float32 metres, Z along the left optical axis (sl.MEASURE.DEPTH); None when depth_mode is NONE."""


def list_cameras() -> list[dict[str, Any]]:
    """Return the connected ZED cameras as plain dicts (serial, model, ...)."""
    import pyzed.sl as sl

    out: list[dict[str, Any]] = []
    for dev in sl.Camera.get_device_list():
        out.append(
            {
                "id": int(dev.id),
                "serial": int(dev.serial_number),
                "model": str(dev.camera_model),
                "state": str(dev.camera_state),
                "input_type": str(dev.input_type),
                "path": str(dev.path),
            }
        )
    return out


def check_device_access() -> list[str]:
    """Return human-readable problems with the device nodes the SDK needs (GMSL2 Jetson).

    The ZED X cameras need read/write access to /dev/video* (image stream) and
    /dev/spsc_bmi* (IMU; udev rule puts them in group "imu"). Without the IMU
    nodes the SDK fails with CAMERA MOTION SENSORS NOT DETECTED.
    """
    import glob
    import grp
    import os
    import stat

    problems: list[str] = []
    for pattern in ("/dev/video*", "/dev/spsc_bmi*"):
        nodes = sorted(glob.glob(pattern))
        if not nodes:
            problems.append(f"no {pattern} device nodes found (driver/capture card not up?)")
            continue
        for node in nodes:
            if os.access(node, os.R_OK | os.W_OK):
                continue
            st = os.stat(node)
            try:
                group = grp.getgrgid(st.st_gid).gr_name
            except KeyError:
                group = str(st.st_gid)
            problems.append(
                f"{node} is not read/writable (mode {stat.filemode(st.st_mode)}, group {group}); "
                f"ask the admin for: sudo usermod -aG {group} $USER, then log in again"
            )
    return problems


def rtcpu_fault_count() -> int | None:
    """Number of camera-coprocessor fault lines in this boot's kernel log (0 = clean).

    On this Jetson (SDK 5.5 / driver 1.4.4, see SETUP.md) a capture error can wedge the
    RTCPU; after that every camera open fails until a reboot. Needs journal read access
    (group systemd-journal); returns None if the journal cannot be read.
    """
    import subprocess

    try:
        out = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-q"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    import re

    pat = re.compile(r"IVC .*failed|RTCPU gone|RCE WATCHDOG|RTCPU is in a bad", re.IGNORECASE)
    return sum(1 for line in out.splitlines() if pat.search(line))


def _boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as f:
            return f.read().strip()
    except OSError:
        return "unknown"


def _session_marker() -> "Path":
    from pathlib import Path

    d = Path(__file__).resolve().parent.parent / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d / f".camera_session_boot_{_boot_id()}"


def note_camera_session_started() -> None:
    """Record that a camera was opened on this boot (SDK 5.6 / driver 1.5.1: the next open fails until a reboot)."""
    import time

    try:
        _session_marker().write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    except OSError:
        pass


def camera_session_already_used(force: bool = False) -> str | None:
    """Message if this boot already had its camera session, else None. See SETUP.md (one open per boot)."""
    if force:
        return None
    m = _session_marker()
    if m.exists():
        return (f"a camera session already ran on this boot ({m.read_text().strip()}); on this driver/SDK the camera streams "
                f"no frames on a second open until the Jetson is rebooted (SETUP.md). Reboot, or pass --force-open to try anyway.")
    return None


def capture_preflight(min_daemon_age_s: float = 60.0, force: bool = False) -> list[str]:
    """Problems that make a ZED open on this Jetson pointless or harmful (empty list = go)."""
    problems = check_device_access()
    used = camera_session_already_used(force)
    if used:
        problems.append(used)
    faults = rtcpu_fault_count()
    if faults:
        problems.append(f"camera coprocessor (RTCPU) has {faults} fault lines in this boot's kernel log: "
                        f"reboot the Jetson before opening a camera again (SETUP.md)")
    age = argus_daemon_age_s()
    if age is None:
        problems.append("nvargus-daemon is not running")
    elif age < min_daemon_age_s:
        problems.append(f"nvargus-daemon restarted {age:.0f}s ago; wait until it is {min_daemon_age_s:.0f}s old")
    return problems


def argus_daemon_age_s() -> float | None:
    """Seconds since NVIDIA's nvargus-daemon (the GMSL2 capture service) started.

    Returns None if it is not running. Opening a ZED X right after that daemon
    restarted has wedged the capture pipeline on this Jetson (see SETUP.md), so
    callers should wait until it is at least a minute old.
    """
    import os

    try:
        clk = os.sysconf("SC_CLK_TCK")
        with open("/proc/uptime", encoding="ascii") as f:
            uptime = float(f.read().split()[0])
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                with open(f"/proc/{pid}/comm", encoding="ascii") as f:
                    if f.read().strip() != "nvargus-daemon":
                        continue
                with open(f"/proc/{pid}/stat", encoding="ascii") as f:
                    fields = f.read().rsplit(")", 1)[1].split()
                start_ticks = int(fields[19])  # field 22 of /proc/<pid>/stat
                return uptime - start_ticks / clk
            except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
                continue
    except OSError:
        return None
    return None


def _to_bgr(data: np.ndarray) -> np.ndarray:
    """Convert a Mat.get_data() view into an owned (H, W, 3) BGR uint8 array."""
    import cv2

    if data.ndim == 3 and data.shape[2] == 4:
        return cv2.cvtColor(data, cv2.COLOR_BGRA2BGR)
    if data.ndim == 3 and data.shape[2] == 3:
        return np.ascontiguousarray(data.copy())
    if data.ndim == 2:
        return cv2.cvtColor(data, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"unexpected image shape {data.shape}")


# sl.Camera objects whose open() failed; kept referenced so they are never closed/freed.
_FAILED_CAMERAS: list[Any] = []


class ZedCamera:
    """Thin wrapper around one ZED camera, images only (no depth, no tracking).

    Usage::

        with ZedCamera(serial=12345, resolution="HD1200", fps=30) as cam:
            print(cam.intrinsics)
            frame = cam.grab()
    """

    def __init__(
        self,
        serial: int | None,
        resolution: str = "HD1200",
        fps: int = 30,
        depth_mode: str = "NONE",
        sdk_verbose: bool = False,
        depth_min_m: float = 0.2,
    ) -> None:
        self.serial_requested = serial
        self.resolution_name = resolution
        self.fps_requested = fps
        self.depth_mode_name = depth_mode
        self.depth_enabled = depth_mode.upper() != "NONE"
        self.depth_min_m = float(depth_min_m)
        self.sdk_verbose = sdk_verbose

        self._sl: Any = None
        self._cam: Any = None
        self._runtime: Any = None
        self._mat: Any = None
        self._index = 0

        self.intrinsics: Intrinsics | None = None
        self.serial: int | None = None
        self.model: str = ""
        self.fps: float = 0.0

    # -- lifecycle -----------------------------------------------------------

    def open(self) -> "ZedCamera":
        import pyzed.sl as sl

        self._sl = sl
        init = sl.InitParameters()
        init.camera_resolution = getattr(sl.RESOLUTION, self.resolution_name)
        init.camera_fps = int(self.fps_requested)
        init.depth_mode = getattr(sl.DEPTH_MODE, self.depth_mode_name)
        init.coordinate_units = sl.UNIT.METER
        init.sdk_verbose = 1 if self.sdk_verbose else 0
        if self.depth_enabled:
            init.depth_minimum_distance = self.depth_min_m   # metres (coordinate_units); the SDK clamps to the camera's minimum
        if self.serial_requested is not None:
            init.set_from_serial_number(int(self.serial_requested))

        cam = sl.Camera()
        err = cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            # Observed with pyzed 5.5 on Jetson (2026-11-19): close() or deallocation of a
            # Camera whose open() failed segfaults. Keep the object referenced, never close it.
            _FAILED_CAMERAS.append(cam)
            raise RuntimeError(f"ZED open failed (serial={self.serial_requested}): {err}")
        self._cam = cam
        note_camera_session_started()
        self._runtime = sl.RuntimeParameters(enable_depth=self.depth_enabled)
        self._mat = sl.Mat()
        self._depth_mat = sl.Mat()

        info = cam.get_camera_information()
        cfg = info.camera_configuration
        left = cfg.calibration_parameters.left_cam
        self.intrinsics = Intrinsics(
            fx=float(left.fx),
            fy=float(left.fy),
            cx=float(left.cx),
            cy=float(left.cy),
            width=int(cfg.resolution.width),
            height=int(cfg.resolution.height),
            disto=tuple(float(x) for x in left.disto),
        )
        self.serial = int(info.serial_number)
        self.model = str(info.camera_model)
        self.fps = float(cfg.fps)
        return self

    def close(self) -> None:
        if self._cam is not None:
            self._cam.close()
            self._cam = None

    def __enter__(self) -> "ZedCamera":
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- grabbing ------------------------------------------------------------

    def grab(self) -> Frame | None:
        """Grab the next left image. Returns None if the SDK reported no frame."""
        if self._cam is None:
            raise RuntimeError("camera is not open")
        sl = self._sl
        err = self._cam.grab(self._runtime)
        host_ts_ns = time.time_ns()
        if err != sl.ERROR_CODE.SUCCESS:
            return None
        self._cam.retrieve_image(self._mat, sl.VIEW.LEFT)
        image_ts_ns = int(self._cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds())
        image = _to_bgr(self._mat.get_data())
        depth = None
        if self.depth_enabled:
            self._cam.retrieve_measure(self._depth_mat, sl.MEASURE.DEPTH)
            depth = np.array(self._depth_mat.get_data(), dtype=np.float32, copy=True)   # invalid pixels are nan/inf
        frame = Frame(image_bgr=image, image_ts_ns=image_ts_ns, host_ts_ns=host_ts_ns, index=self._index, depth=depth)
        self._index += 1
        return frame

    def describe(self) -> str:
        i = self.intrinsics
        intr = (
            f"{i.width}x{i.height} fx={i.fx:.1f} fy={i.fy:.1f} cx={i.cx:.1f} cy={i.cy:.1f}"
            if i is not None
            else "n/a"
        )
        return f"ZED {self.model} serial={self.serial} fps={self.fps:g} left intrinsics: {intr}"
