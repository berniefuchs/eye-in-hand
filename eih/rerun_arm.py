"""Rerun digital twin of the arm: link meshes from the MuJoCo model, live transforms, scalars, camera frame.

The supervisor hosts the rerun gRPC server (and the web viewer); other processes
(the camera stream) connect to the same server with the same recording id so
everything shares one timeline. rerun is imported lazily.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np

from eih.arm_safety import ForwardKinematics
from eih.frames import matrix_to_quat_xyzw, quat_wxyz_to_matrix

APP_ID = "eih"


class ArmRerunLogger:
    def __init__(self, fk: ForwardKinematics, camera_body: str, cam_intrinsics: dict[str, Any] | None = None) -> None:
        import rerun as rr

        self.rr = rr
        self.fk = fk
        self.camera_body = camera_body
        self.cam_intrinsics = cam_intrinsics or {}
        self.recording_id = str(uuid.uuid4())
        self.uri: str | None = None
        self._mesh_entities: list[tuple[str, int]] = []   # (entity path, body id)

    # ------------------------------------------------------------------ setup

    def serve(self, grpc_port: int, web_port: int | None) -> str:
        rr = self.rr
        rr.init(APP_ID, recording_id=self.recording_id)
        self.uri = rr.serve_grpc(grpc_port=int(grpc_port))
        if web_port:
            rr.serve_web_viewer(web_port=int(web_port), open_browser=False, connect_to=self.uri)
        self.log_static()
        return self.uri

    def log_static(self) -> None:
        rr = self.rr
        mujoco = self.fk._mj
        m = self.fk.model
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.log("world/base_axes", rr.Arrows3D(origins=np.zeros((3, 3)), vectors=np.eye(3) * 0.1,
                                              colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]]), static=True)
        for gid in range(m.ngeom):
            if m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            bid = int(m.geom_bodyid[gid])
            body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid)
            mid = int(m.geom_dataid[gid])
            va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
            verts = m.mesh_vert[va:va + vn].astype(np.float32)
            faces = m.mesh_face[fa:fa + fn].astype(np.uint32)
            R = quat_wxyz_to_matrix(m.geom_quat[gid])
            verts = (verts @ R.T + m.geom_pos[gid]).astype(np.float32)   # geom pose within the body
            path = f"world/arm/{body}"
            rr.log(f"{path}/mesh", rr.Mesh3D(vertex_positions=verts, triangle_indices=faces,
                                             albedo_factor=[200, 200, 210, 255]), static=True)
            self._mesh_entities.append((path, bid))
        if self.cam_intrinsics:
            ci = self.cam_intrinsics
            rr.log(f"world/camera", rr.ViewCoordinates.RDF, static=True)   # optical frame: x right, y down, z forward
            rr.log("world/camera/image", rr.Pinhole(focal_length=[float(ci["fx"]), float(ci["fy"])],
                                                    principal_point=[float(ci["cx"]), float(ci["cy"])],
                                                    width=int(ci["width"]), height=int(ci["height"]),
                                                    image_plane_distance=0.15), static=True)

    # ------------------------------------------------------------------ per tick

    def log_tick(self, host_ts_ns: int, q: np.ndarray, q_cmd: np.ndarray | None, mode: str,
                 ee: np.ndarray | None, cam_pose: tuple[np.ndarray, np.ndarray] | None, safety: list[str]) -> None:
        rr = self.rr
        rr.set_time("jetson_time", timestamp=np.datetime64(int(host_ts_ns), "ns"))
        poses = self.fk.all_body_poses(q)
        for path, bid in self._mesh_entities:
            name = path.rsplit("/", 1)[1]
            if name in poses:
                p, R = poses[name]
                rr.log(path, rr.Transform3D(translation=p, quaternion=matrix_to_quat_xyzw(R)))
        for i in range(min(6, len(q))):
            rr.log(f"arm/q/j{i + 1}", rr.Scalars([float(np.degrees(q[i]))]))
            if q_cmd is not None:
                rr.log(f"arm/err/j{i + 1}", rr.Scalars([float(np.degrees(q[i] - q_cmd[i]))]))
        if ee is not None:
            rr.log("world/ee", rr.Points3D([ee], radii=0.01, colors=[[255, 120, 0]]))
        if cam_pose is not None:
            p, R = cam_pose
            rr.log("world/camera", rr.Transform3D(translation=p, quaternion=matrix_to_quat_xyzw(R)))
        rr.log("arm/mode", rr.TextLog(mode))
        if safety:
            rr.log("arm/safety", rr.TextLog(", ".join(safety), level="WARN"))


def connect_to_supervisor_recording(uri: str, recording_id: str) -> Any:
    """For a second process (camera stream): join the supervisor's recording on its gRPC server."""
    import rerun as rr

    rr.init(APP_ID, recording_id=recording_id)
    rr.connect_grpc(uri)
    return rr
