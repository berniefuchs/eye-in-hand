"""AprilTag detection with pupil-apriltags (AprilTag 3 bindings).

Conventions (verified locally against a synthetic tag on 2026-11-18):
  * detect() wants a grayscale uint8 image.
  * camera_params = (fx, fy, cx, cy) in pixels, tag_size in metres.
  * tag_size is the edge length of the outer black square of the tag.
  * pose_t (3,1) is the tag centre in the camera frame, metres, with the usual
    optical axes: x right, y down, z forward. pose_R (3,3) maps tag-frame
    vectors into the camera frame. Only pose_t is used for localization; the
    tag-frame axis convention of pose_R has not been checked yet.
"""

from __future__ import annotations

import time
import types
from dataclasses import dataclass
from typing import Any

import numpy as np

from eih.camera import Intrinsics


def quad_centre(corners: np.ndarray) -> np.ndarray:
    """Image of the 3D tag centre: the intersection of the quad's diagonals.

    Perspective projection preserves incidence, so the diagonals of the projected square
    still cross at the projection of its centre. The mean of the four corners does not:
    under an oblique view it is biased towards the far side (5 px = 2.4 mm at 0.45 m for a
    16 cm tag tilted 10 deg, 15 px = 7 mm at 40 deg). Corner order: any cyclic order.
    Falls back to the mean if the quad is degenerate."""
    c = np.asarray(corners, float)
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = c[0], c[2], c[1], c[3]
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(d) < 1e-9:
        return c.mean(axis=0)
    a, b = x1 * y2 - y1 * x2, x3 * y4 - y3 * x4
    return np.array([(a * (x3 - x4) - (x1 - x2) * b) / d, (a * (y3 - y4) - (y1 - y2) * b) / d])


@dataclass
class TagDetection:
    tag_id: int
    family: str
    corners: np.ndarray
    """(4, 2) pixel coordinates."""
    center: np.ndarray
    """(2,) pixel coordinates."""
    decision_margin: float
    hamming: int
    t_cam: np.ndarray | None = None
    """(3,) tag centre in the camera frame, metres (None if pose not estimated)."""
    R_cam: np.ndarray | None = None
    """(3, 3) rotation tag->camera (None if pose not estimated)."""
    pose_err: float | None = None


ARUCO_DICTS = {  # family name in configs -> OpenCV predefined dictionary attribute
    "aruco_4x4_50": "DICT_4X4_50", "aruco_4x4_100": "DICT_4X4_100", "aruco_4x4_250": "DICT_4X4_250",
    "aruco_5x5_50": "DICT_5X5_50", "aruco_5x5_100": "DICT_5X5_100", "aruco_6x6_50": "DICT_6X6_50",
    "aruco_6x6_250": "DICT_6X6_250", "aruco_original": "DICT_ARUCO_ORIGINAL",
}


class _ArucoBackend:
    """OpenCV ArUco detector with the same output shape as pupil_apriltags (pose by planar PnP)."""

    def __init__(self, family: str, quad_decimate: float) -> None:
        import cv2

        self.cv2 = cv2
        self.dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICTS[family]))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, params)
        self.decimate = max(1, int(round(quad_decimate)))

    def detect(self, gray: np.ndarray, estimate_tag_pose: bool, camera_params: Any, tag_size: Any) -> list:
        cv2 = self.cv2
        img = gray[:: self.decimate, :: self.decimate] if self.decimate > 1 else gray
        corners, ids, _ = self.detector.detectMarkers(img)
        out = []
        if ids is None:
            return out
        for c, i in zip(corners, ids.ravel()):
            pts = np.asarray(c[0], float) * self.decimate
            if self.decimate > 1:   # refine the corners on the full-resolution image
                pts = cv2.cornerSubPix(gray, pts.astype(np.float32), (5, 5), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)).astype(float)
            d = types.SimpleNamespace(tag_id=int(i), tag_family=f"aruco", hamming=0, decision_margin=100.0,
                                      corners=pts, center=quad_centre(pts), pose_t=None, pose_R=None, pose_err=None)
            if estimate_tag_pose and camera_params is not None and tag_size:
                fx, fy, cx, cy = camera_params
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
                s = float(tag_size) / 2
                obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)   # ArUco corner order: TL, TR, BR, BL
                ok, rvec, tvec = cv2.solvePnP(obj, pts, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok:
                    d.pose_t = tvec.reshape(3, 1)
                    d.pose_R, _ = cv2.Rodrigues(rvec)
                    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
                    d.pose_err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pts, axis=1)))
            out.append(d)
        return out


class TagDetector:
    """Wrapper around pupil_apriltags.Detector (AprilTag families) or OpenCV ArUco, with timing."""

    def __init__(
        self,
        family: str = "tag36h11",
        nthreads: int = 4,
        quad_decimate: float = 1.0,
        quad_sigma: float = 0.0,
        refine_edges: bool = True,
        decode_sharpening: float = 0.25,
    ) -> None:
        self.family = family
        if family in ARUCO_DICTS:
            self._det: Any = _ArucoBackend(family, quad_decimate)
            return
        from pupil_apriltags import Detector

        self._det = Detector(
            families=family,
            nthreads=int(nthreads),
            quad_decimate=float(quad_decimate),
            quad_sigma=float(quad_sigma),
            refine_edges=1 if refine_edges else 0,
            decode_sharpening=float(decode_sharpening),
            debug=0,
        )

    @classmethod
    def from_config(cls, tags_cfg: dict[str, Any]) -> "TagDetector":
        return cls(
            family=str(tags_cfg.get("family", "tag36h11")),
            nthreads=int(tags_cfg.get("nthreads", 4)),
            quad_decimate=float(tags_cfg.get("quad_decimate", 1.0)),
            quad_sigma=float(tags_cfg.get("quad_sigma", 0.0)),
            refine_edges=bool(tags_cfg.get("refine_edges", True)),
            decode_sharpening=float(tags_cfg.get("decode_sharpening", 0.25)),
        )

    def detect(
        self,
        gray: np.ndarray,
        intrinsics: Intrinsics | None = None,
        tag_size_m: float | None = None,
    ) -> tuple[list[TagDetection], float]:
        """Detect tags. Returns (detections, latency_s).

        Pose is estimated only if both intrinsics and a positive tag size are given.
        """
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("detect() expects a (H, W) uint8 grayscale image")
        estimate = intrinsics is not None and tag_size_m is not None and tag_size_m > 0
        t0 = time.perf_counter()
        raw = self._det.detect(
            gray,
            estimate_tag_pose=estimate,
            camera_params=intrinsics.camera_params if estimate else None,
            tag_size=float(tag_size_m) if estimate else None,
        )
        latency = time.perf_counter() - t0

        out: list[TagDetection] = []
        for r in raw:
            fam = r.tag_family
            if isinstance(fam, bytes):
                fam = fam.decode()
            det = TagDetection(
                tag_id=int(r.tag_id),
                family=str(fam),
                corners=np.asarray(r.corners, dtype=float).reshape(4, 2),
                center=quad_centre(np.asarray(r.corners, dtype=float).reshape(4, 2)),
                decision_margin=float(r.decision_margin),
                hamming=int(r.hamming),
            )
            if estimate and r.pose_t is not None:
                det.t_cam = np.asarray(r.pose_t, dtype=float).reshape(3)
                det.R_cam = np.asarray(r.pose_R, dtype=float).reshape(3, 3)
                det.pose_err = float(r.pose_err) if r.pose_err is not None else None
            out.append(det)
        return out, latency


def to_gray(image_bgr: np.ndarray) -> np.ndarray:
    import cv2

    if image_bgr.ndim == 2:
        return image_bgr
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def draw_detections(image_bgr: np.ndarray, dets: list[TagDetection]) -> np.ndarray:
    """Return a copy of the image with tag outlines, IDs and translations drawn."""
    import cv2

    img = image_bgr.copy()
    for d in dets:
        pts = d.corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        c = tuple(int(v) for v in d.center)
        cv2.circle(img, c, 4, (0, 0, 255), -1)
        label = f"id {d.tag_id}"
        if d.t_cam is not None:
            x, y, z = d.t_cam
            label += f" ({x:+.3f}, {y:+.3f}, {z:.3f}) m"
        cv2.putText(img, label, (c[0] + 8, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return img


def depth_at_tag(depth: np.ndarray | None, corners: np.ndarray, shrink: float = 0.5) -> float | None:
    """Median stereo depth (metres, Z along the optical axis) over the inner part of the tag quad.

    The quad is shrunk towards its centre by `shrink` so the border pixels, where stereo
    matching smears over the edge, are left out. Returns None without a depth map or
    without valid (finite, positive) pixels; comparable to TagDetection.t_cam[2].
    """
    if depth is None:
        return None
    import cv2

    c = np.asarray(corners, float)
    inner = c.mean(axis=0) + shrink * (c - c.mean(axis=0))
    mask = np.zeros(depth.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(inner).astype(np.int32), 1)
    vals = depth[mask.astype(bool)]
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if vals.size < 5:
        return None
    return float(np.median(vals))
