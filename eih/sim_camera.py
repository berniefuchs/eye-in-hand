"""Synthetic camera: projects a known tag through the FK camera pose and the real intrinsics.

Produces the same records as scripts/camera_stream.py (one dict per frame with a
``tags`` list), so the session loader and the estimators cannot tell simulated
from real data. Visibility: tag centre inside the image, in front of the camera,
viewing angle below a limit. Noise: Gaussian pixel noise on each corner; the
range comes from the noisy apparent size exactly as the AprilTag pose does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from eih.camera import Intrinsics
from eih.tags import quad_centre
from eih.frames import matrix_to_quat_xyzw


@dataclass
class Tag:
    tag_id: int
    pos: np.ndarray            # (3,) centre in the base frame
    R: np.ndarray              # (3,3) tag frame -> base; tag plane is x-y, normal is +z (towards the camera side)
    size_m: float

    def corners_base(self) -> np.ndarray:
        s = self.size_m / 2
        local = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)   # AprilTag corner order
        return self.pos + local @ self.R.T


def range_sigma(dist_m: float, sigma_px: float, fx: float, tag_size_m: float) -> float:
    """Depth noise of a size-based / planar-PnP range at a given distance (same model as SyntheticCamera)."""
    edge_px = fx * tag_size_m / dist_m
    return dist_m * sigma_px * np.sqrt(2.0) / max(edge_px, 1.0)


@dataclass
class SyntheticCamera:
    intr: Intrinsics
    sigma_px: float = 1.0           # corner pixel noise (std)
    max_view_angle_deg: float = 70.0
    min_z_m: float = 0.05
    seed: int = 0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def project(self, cam_pos: np.ndarray, cam_R: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
        """(N,3) base-frame points -> (N,2) pixels, or None if any point is behind the camera."""
        P = (np.asarray(pts, float) - cam_pos) @ cam_R          # = R^T (p - c) row-wise
        if np.any(P[:, 2] < self.min_z_m):
            return None
        return np.column_stack([self.intr.fx * P[:, 0] / P[:, 2] + self.intr.cx, self.intr.fy * P[:, 1] / P[:, 2] + self.intr.cy])

    def observe(self, cam_pos: np.ndarray, cam_R: np.ndarray, tag: Tag) -> dict[str, Any] | None:
        """One tag record (as in camera.jsonl) or None if the tag is not detectable."""
        rel = tag.pos - cam_pos
        dist = float(np.linalg.norm(rel))
        view = np.degrees(np.arccos(np.clip(-(tag.R[:, 2] @ rel) / dist, -1, 1)))   # angle between tag normal and ray to camera
        if view > self.max_view_angle_deg:
            return None
        px = self.project(cam_pos, cam_R, tag.corners_base())
        if px is None:
            return None
        px = px + self.rng.normal(0, self.sigma_px, px.shape)
        centre = quad_centre(px)
        if not (0 <= centre[0] < self.intr.width and 0 <= centre[1] < self.intr.height):
            return None
        # Range as a planar PnP solve on the four corners would give it: unbiased, with a depth
        # error that grows with distance^2 / (focal length * tag size), i.e. with the inverse of the
        # tag's apparent size in pixels; sqrt(2) for four corners of independent noise.
        edge_px = self.intr.fx * tag.size_m / dist
        sigma_r = dist * self.sigma_px * np.sqrt(2.0) / max(edge_px, 1.0)
        rng_m = dist + self.rng.normal(0, sigma_r)
        d = np.array([(centre[0] - self.intr.cx) / self.intr.fx, (centre[1] - self.intr.cy) / self.intr.fy, 1.0])
        t_cam = d / np.linalg.norm(d) * rng_m
        R_cam = cam_R.T @ tag.R
        return {
            "id": tag.tag_id,
            "t_cam": t_cam.round(5).tolist(),
            "q_cam_xyzw": matrix_to_quat_xyzw(R_cam).round(6).tolist(),
            "corners": px.round(2).tolist(),
            "margin": 100.0,
            "pose_err": 0.0,
        }
