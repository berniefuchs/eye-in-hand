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
from dataclasses import dataclass
from typing import Any

import numpy as np

from eih.camera import Intrinsics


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


class TagDetector:
    """Wrapper around pupil_apriltags.Detector with timing."""

    def __init__(
        self,
        family: str = "tag36h11",
        nthreads: int = 4,
        quad_decimate: float = 1.0,
        quad_sigma: float = 0.0,
        refine_edges: bool = True,
        decode_sharpening: float = 0.25,
    ) -> None:
        from pupil_apriltags import Detector

        self.family = family
        self._det: Any = Detector(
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
                center=np.asarray(r.center, dtype=float).reshape(2),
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
