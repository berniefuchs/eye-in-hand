"""Rendered camera: MuJoCo draws the scene (arm, table, textured AprilTag) and the real detector runs on it.

Purpose (plan step 7): check the synthetic camera's assumptions. The geometric
camera in eih.sim_camera assumes perfect projection plus Gaussian pixel noise and
always-successful detection below a viewing-angle limit. Rendering the tag with
the actual tag36h11 pattern and running pupil_apriltags on the image measures
detection rate, corner noise and range error against viewing angle and distance.

Rendering uses MuJoCo's offscreen renderer (MUJOCO_GL=egl by default; glfw as
fallback). Camera convention: MuJoCo cameras look along -z with +y up; our optical
frame has +z forward and +y down, so R_mujoco = R_optical @ diag(1, -1, -1).
"""

from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from eih.camera import Intrinsics
from eih.frames import matrix_to_quat_xyzw
from eih.sim_camera import Tag
from eih.tags import TagDetection, TagDetector

FLIP_YZ = np.diag([1.0, -1.0, -1.0])
_DETECTOR: TagDetector | None = None


def _shared_detector() -> TagDetector:
    """One detector per process: pupil_apriltags' destructor segfaults when detectors are garbage-collected."""
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = TagDetector(quad_decimate=2.0, nthreads=4)
    return _DETECTOR


def tag_texture_png(tag_id: int, px: int = 400, border_px: int = 60) -> tuple[str, float]:
    """Write a tag36h11 image with a white quiet zone; returns (png path, black-square fraction of the image width)."""
    import cv2

    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag = cv2.aruco.generateImageMarker(d, tag_id, px)
    canvas = np.full((px + 2 * border_px, px + 2 * border_px), 255, np.uint8)
    canvas[border_px:border_px + px, border_px:border_px + px] = tag
    path = os.path.join(tempfile.gettempdir(), f"eih_tag36h11_{tag_id}_{px}.png")
    cv2.imwrite(path, cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB))
    return path, px / (px + 2 * border_px)


def tag_bits(tag_id: int) -> np.ndarray:
    """Bit pattern of a tag36h11 tag including its black border (8x8); 0 = black, 1 = white."""
    import cv2

    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    n = d.markerSize + 2                               # data bits + 1-cell border each side
    img = cv2.aruco.generateImageMarker(d, tag_id, n)  # one pixel per cell
    return (np.asarray(img) > 127).astype(int)


def build_scene_xml(base_xml_path: str, tag: Tag, width: int, height: int, hide_arm: bool = False) -> str:
    """Copy of the arm model with lights, a table, the textured tag and a mocap camera body; returns the new path."""
    tree = ET.parse(base_xml_path)
    root = tree.getroot()
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    glob = vis.find("global")
    if glob is None:
        glob = ET.SubElement(vis, "global")
    glob.set("offwidth", str(width))
    glob.set("offheight", str(height))
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "material", name="tag_black", rgba="0.03 0.03 0.03 1", specular="0", shininess="0", reflectance="0")
    ET.SubElement(asset, "material", name="tag_white", rgba="0.96 0.96 0.96 1", specular="0", shininess="0", reflectance="0")
    ET.SubElement(asset, "material", name="table_mat", rgba="0.75 0.72 0.65 1", specular="0.1", shininess="0.1")
    wb = root.find("worldbody")
    ET.SubElement(wb, "light", pos="0.5 0.5 1.5", dir="-0.3 -0.3 -1", diffuse="0.7 0.7 0.7", specular="0.1 0.1 0.1", directional="false")
    ET.SubElement(wb, "light", pos="-0.5 0.5 1.5", dir="0.3 -0.3 -1", diffuse="0.5 0.5 0.5", specular="0 0 0", directional="false")
    # table 2 mm below z = 0 so a tag whose printed surface is at z = 0 sits on it with its quiet zone visible
    ET.SubElement(wb, "geom", name="table", type="plane", size="1.5 1.5 0.01", pos="0 0 -0.002", material="table_mat", contype="0", conaffinity="0")
    # The tag as geometry (no texture: software renderers mangle textures at oblique angles):
    # one thin box per bit cell of the tag36h11 pattern on a white quiet-zone box, all in a tag body.
    q = matrix_to_quat_xyzw(tag.R)
    # the black cells' top faces end up 1.6 mm above the body origin (quiet box 0.8 mm + cell box 0.8 mm):
    # shift the body down along the tag normal so the printed surface lies exactly at tag.pos
    body_pos = np.asarray(tag.pos, float) - tag.R[:, 2] * 0.0016
    body = ET.SubElement(wb, "body", name="tag_body", pos=" ".join(f"{v:.6f}" for v in body_pos),
                         quat=f"{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}")
    bits = tag_bits(tag.tag_id)                        # (n, n) 0 = black, 1 = white, border included
    n = bits.shape[0]
    cell = tag.size_m / n
    quiet = tag.size_m * 0.75                          # white quiet zone around the black square
    ET.SubElement(body, "geom", name="tag_quiet", type="box", size=f"{quiet} {quiet} 0.0004", pos="0 0 0.0004",
                  material="tag_white", contype="0", conaffinity="0")
    for i in range(n):
        for j in range(n):
            if bits[i, j]:
                continue                               # white cells: the quiet-zone box shows through
            x = (j - (n - 1) / 2) * cell               # image column -> tag x
            y = ((n - 1) / 2 - i) * cell               # image row -> tag y (up)
            ET.SubElement(body, "geom", type="box", size=f"{cell / 2:.6f} {cell / 2:.6f} 0.0004", pos=f"{x:.6f} {y:.6f} 0.0012",
                          material="tag_black", contype="0", conaffinity="0")
    cam_body = ET.SubElement(wb, "body", name="render_cam_body", mocap="true", pos="0 0 0.5")
    ET.SubElement(cam_body, "camera", name="render_cam", fovy="60")
    if hide_arm:
        for geom in root.iter("geom"):
            if geom.get("type") == "mesh":
                geom.set("rgba", "0 0 0 0")
    out = os.path.join(os.path.dirname(os.path.abspath(base_xml_path)), "eih_render_scene.xml")
    tree.write(out)
    return out


@dataclass
class RenderedObservation:
    image: np.ndarray                       # (H, W) gray
    detection: TagDetection | None
    record: dict[str, Any] | None           # camera.jsonl-style tag record (t_cam from the real pose solve)


class RenderedCamera:
    """Renders the scene from an arbitrary camera pose and runs the real AprilTag detector."""

    def __init__(self, base_xml_path: str, tag: Tag, intr: Intrinsics, hide_arm: bool = False, backend: str | None = None) -> None:
        os.environ.setdefault("MUJOCO_GL", backend or "egl")
        import mujoco

        self.mj = mujoco
        self.tag = tag
        self.width, self.height = int(intr.width), int(intr.height)
        self.fovy_deg = float(np.degrees(2 * np.arctan(self.height / (2 * intr.fy))))
        # the renderer's own intrinsics: fx = fy from the fovy, principal point at the image centre
        f = self.height / 2 / np.tan(np.radians(self.fovy_deg) / 2)
        self.intr = Intrinsics(fx=f, fy=f, cx=self.width / 2, cy=self.height / 2, width=self.width, height=self.height)
        self.xml_path = build_scene_xml(base_xml_path, tag, self.width, self.height, hide_arm)
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "render_cam")
        self.model.cam_fovy[cam_id] = self.fovy_deg
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "render_cam_body")
        self.mocap_id = int(self.model.body_mocapid[self.body_id])
        self.renderer = mujoco.Renderer(self.model, self.height, self.width)
        self.detector = _shared_detector()

    def set_arm(self, q: np.ndarray) -> None:
        n = min(len(q), self.model.nq)
        self.data.qpos[:n] = np.asarray(q, float)[:n]

    def render(self, cam_pos: np.ndarray, cam_R: np.ndarray) -> np.ndarray:
        """Gray image from the optical pose (position, rotation camera->base)."""
        import cv2

        R_mj = np.asarray(cam_R, float) @ FLIP_YZ
        q = matrix_to_quat_xyzw(R_mj)
        self.data.mocap_pos[self.mocap_id] = np.asarray(cam_pos, float)
        self.data.mocap_quat[self.mocap_id] = [q[3], q[0], q[1], q[2]]
        self.mj.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera="render_cam")
        rgb = self.renderer.render()
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    def observe(self, cam_pos: np.ndarray, cam_R: np.ndarray) -> RenderedObservation:
        img = self.render(cam_pos, cam_R)
        dets, _ = self.detector.detect(img, self.intr, self.tag.size_m)
        dets = [d for d in dets if d.tag_id == self.tag.tag_id]
        if not dets:
            return RenderedObservation(img, None, None)
        d = dets[0]
        rec = {"id": d.tag_id, "t_cam": None if d.t_cam is None else d.t_cam.round(5).tolist(),
               "q_cam_xyzw": None if d.R_cam is None else matrix_to_quat_xyzw(d.R_cam).round(6).tolist(),
               "corners": d.corners.round(2).tolist(), "margin": round(d.decision_margin, 1), "pose_err": d.pose_err}
        return RenderedObservation(img, d, rec)

    def close(self) -> None:
        self.renderer.close()
