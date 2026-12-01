"""Rerun digital twin of the arm: link meshes from the MuJoCo model, live transforms, scalars, camera frame.

The supervisor hosts the rerun gRPC server (and the web viewer); other processes
(the camera stream) connect to the same server with the same recording id so
everything shares one timeline. rerun is imported lazily.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from eih.arm_safety import ForwardKinematics
from eih.frames import matrix_to_quat_xyzw, quat_wxyz_to_matrix

SHARED_RECORDING_ID = "eih-bench"   # one recording for the supervisor and camera_stream, whichever starts first
APP_ID = "eih"


class ArmRerunLogger:
    def __init__(self, fk: ForwardKinematics, camera_body: str, cam_intrinsics: dict[str, Any] | None = None,
                 twin_rate_hz: float = 20.0, meshes: bool = True) -> None:
        import rerun as rr

        self.rr = rr
        self.fk = fk
        self.camera_body = camera_body
        self.cam_intrinsics = cam_intrinsics or {}
        self.recording_id = SHARED_RECORDING_ID   # was a uuid: a second recording hides the camera stream in the viewer
        self.uri: str | None = None
        self._mesh_entities: list[tuple[str, int]] = []   # (entity path, body id)
        self.meshes = meshes
        self.min_period_ns = int(1e9 / twin_rate_hz) if twin_rate_hz > 0 else 0
        self._last_logged_ns: int | None = None
        self._last_mode: str | None = None

    # ------------------------------------------------------------------ setup

    def serve(self, grpc_port: int, web_port: int | None, server_memory_limit: str = "64MB") -> str:
        """Serve the rerun gRPC server (+ web viewer), or join the server already on these ports
        (e.g. camera_stream started first and serves its own viewer). The check happens up front:
        rerun's serve call only logs a port clash instead of raising."""
        rr = self.rr
        self.joined = port_in_use(int(grpc_port)) or (web_port is not None and port_in_use(int(web_port)))
        rr.init(APP_ID, recording_id=self.recording_id)
        if self.joined:
            self.uri = f"rerun+http://127.0.0.1:{int(grpc_port)}/proxy"
            rr.connect_grpc(self.uri)
        else:
            self.uri = rr.serve_grpc(grpc_port=int(grpc_port), server_memory_limit=server_memory_limit)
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
            if not self.meshes or m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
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
        """Log one tick; decimated to twin_rate_hz (safety events and mode changes always go through)."""
        rr = self.rr
        due = self._last_logged_ns is None or host_ts_ns - self._last_logged_ns >= self.min_period_ns
        if not due and not safety and mode == self._last_mode:
            return
        self._last_logged_ns = host_ts_ns
        rr.set_time("jetson_time", timestamp=np.datetime64(int(host_ts_ns), "ns"))
        poses = self.fk.all_body_poses(q)
        for path, bid in self._mesh_entities:
            name = path.rsplit("/", 1)[1]
            if name in poses:
                p, R = poses[name]
                rr.log(path, rr.Transform3D(translation=p, quaternion=matrix_to_quat_xyzw(R)))
        if not self.meshes:   # stick figure through the link origins
            chain = [poses[n][0] for n in ("base", "link1", "link2", "link3", "link4", "link5", "gripper") if n in poses]
            rr.log("world/arm/stick", rr.LineStrips3D([chain], radii=0.012, colors=[[200, 200, 210]]))
        for i in range(min(6, len(q))):
            rr.log(f"arm/q/j{i + 1}", rr.Scalars([float(np.degrees(q[i]))]))
            if q_cmd is not None:
                rr.log(f"arm/err/j{i + 1}", rr.Scalars([float(np.degrees(q[i] - q_cmd[i]))]))
        if ee is not None:
            rr.log("world/ee", rr.Points3D([ee], radii=0.01, colors=[[255, 120, 0]]))
        if cam_pose is not None:
            p, R = cam_pose
            rr.log("world/camera", rr.Transform3D(translation=p, quaternion=matrix_to_quat_xyzw(R)))
        if mode != self._last_mode:
            rr.log("arm/mode", rr.TextLog(mode))
            self._last_mode = mode
        if safety:
            rr.log("arm/safety", rr.TextLog(", ".join(safety), level="WARN"))


EST_COLORS = {"observer": [66, 133, 244], "ls_observer": [255, 140, 0], "ekf": [52, 168, 83]}


def log_tag_truth(rr: Any, pos: np.ndarray, R: np.ndarray | None = None, size_m: float = 0.08, tag_id: int = 7) -> None:
    """Static: the true tag as a black square with its id (simulated sessions / probed truth)."""
    pos = np.asarray(pos, float)
    if R is None:
        R = np.eye(3)
    s = size_m / 2
    local = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0], [-s, s, 0]], float)
    rr.log("world/tag_truth", rr.LineStrips3D([pos + local @ R.T], colors=[[0, 0, 0]], radii=0.002, labels=[f"tag {tag_id} (truth)"]), static=True)
    rr.log("world/tag_truth/center", rr.Points3D([pos], radii=0.006, colors=[[0, 0, 0]]), static=True)


def log_estimates(rr: Any, host_ts_ns: int, estimates: dict[str, tuple[np.ndarray, np.ndarray | None]], truth: np.ndarray | None) -> None:
    """Per update: each estimator's position estimate (and the EKF's 1-sigma ellipsoid) plus error-vs-time scalars."""
    rr.set_time("jetson_time", timestamp=np.datetime64(int(host_ts_ns), "ns"))
    for name, (p_hat, P) in estimates.items():
        color = EST_COLORS.get(name, [200, 200, 200])
        rr.log(f"world/estimates/{name}", rr.Points3D([p_hat], radii=0.008, colors=[color], labels=[name]))
        if truth is not None:
            rr.log(f"est/{name}/error_cm", rr.Scalars([float(np.linalg.norm(p_hat - truth) * 100)]))
            rr.log(f"world/estimates/{name}/to_truth", rr.LineStrips3D([[p_hat, truth]], colors=[color], radii=0.001))
        if P is not None:
            w, V = np.linalg.eigh(np.asarray(P, float))
            w = np.clip(w, 1e-10, None)
            if np.linalg.det(V) < 0:
                V[:, 0] = -V[:, 0]
            rr.log(f"world/estimates/{name}/cov", rr.Ellipsoids3D(centers=[p_hat], half_sizes=[np.sqrt(w)], quaternions=[matrix_to_quat_xyzw(V)],
                                                                 colors=[color + [60]], fill_mode="solid"))


def log_tag_observation(rr: Any, host_ts_ns: int, cam_pos: np.ndarray, cam_R: np.ndarray, t_cam: np.ndarray | None) -> None:
    """The tag as seen: a point in the camera frame (so it sits in front of the frustum) and the line of sight."""
    rr.set_time("jetson_time", timestamp=np.datetime64(int(host_ts_ns), "ns"))
    if t_cam is None:
        rr.log("world/camera/tags", rr.Clear(recursive=False))
        rr.log("world/line_of_sight", rr.Clear(recursive=False))
        return
    rr.log("world/camera/tags", rr.Points3D([t_cam], radii=0.008, colors=[[0, 200, 0]]))
    p_base = cam_pos + cam_R @ np.asarray(t_cam, float)
    rr.log("world/line_of_sight", rr.LineStrips3D([[cam_pos, p_base]], colors=[[0, 200, 0]], radii=0.0015))


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """True if something already listens on host:port."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, int(port))) == 0


def connect_to_supervisor_recording(uri: str, recording_id: str) -> Any:
    """For a second process (camera stream): join the supervisor's recording on its gRPC server."""
    import rerun as rr

    rr.init(APP_ID, recording_id=recording_id)
    rr.connect_grpc(uri)
    return rr
