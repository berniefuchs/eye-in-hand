"""Session loader: joins the supervisor's state.jsonl with the camera stream's camera.jsonl.

For every camera frame that saw a tag it gives the camera pose at the image time
(interpolated from the 50 Hz joint log: position linearly, orientation by
normalized quaternion interpolation) and the tag observation, as
``eih.estimators.Measurement`` objects ready for any estimator. Simulated and
real sessions have the same layout, so the same code evaluates both.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eih.camera import Intrinsics
from eih.tags import quad_centre
from eih.estimators import Measurement
from eih.frames import quat_wxyz_to_matrix


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


@dataclass
class Session:
    path: Path
    state: list[dict[str, Any]]
    camera: list[dict[str, Any]]
    camera_info: dict[str, Any]
    truth: dict[str, Any] = field(default_factory=dict)     # simulated sessions: {"tags": {id: [x,y,z]}, ...}

    # ----------------------------------------------------------- loading

    @classmethod
    def load(cls, path: str | Path, camera_path: str | Path | None = None) -> "Session":
        """Load a session; camera_path points at a separate camera-stream folder when the stream was
        started before the supervisor (one camera session per boot) and logged on its own."""
        p = Path(path)
        c = Path(camera_path) if camera_path else p
        info = json.loads((c / "camera_info.json").read_text()) if (c / "camera_info.json").exists() else {}
        truth = json.loads((p / "truth.json").read_text()) if (p / "truth.json").exists() else {}
        return cls(p, _read_jsonl(p / "state.jsonl"), _read_jsonl(c / "camera.jsonl"), info, truth)

    @property
    def intrinsics(self) -> Intrinsics:
        i = self.camera_info.get("intrinsics")
        if not i:
            raise ValueError(f"{self.path}: camera_info.json has no intrinsics")
        return Intrinsics(fx=i["fx"], fy=i["fy"], cx=i["cx"], cy=i["cy"], width=int(i["width"]), height=int(i["height"]),
                          disto=tuple(i.get("disto", ())))

    # ----------------------------------------------------------- camera pose at image time

    def _pose_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows = [r for r in self.state if r.get("cam_pos") is not None and r.get("cam_quat_xyzw") is not None]
        if len(rows) < 2:
            raise ValueError(f"{self.path}: state.jsonl has no camera poses (older supervisor?)")
        t = np.array([r["host_ts_ns"] for r in rows], dtype=np.int64)
        pos = np.array([r["cam_pos"] for r in rows], float)
        quat = np.array([r["cam_quat_xyzw"] for r in rows], float)
        # keep quaternion signs continuous for interpolation
        for k in range(1, len(quat)):
            if quat[k] @ quat[k - 1] < 0:
                quat[k] = -quat[k]
        return t, pos, quat

    def camera_pose_at(self, ts_ns: int, arrays: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        t, pos, quat = arrays or self._pose_arrays()
        if ts_ns < t[0] or ts_ns > t[-1]:
            return None
        k = int(np.searchsorted(t, ts_ns, side="right") - 1)
        k = min(max(k, 0), len(t) - 2)
        a = (ts_ns - t[k]) / max(t[k + 1] - t[k], 1)
        p = (1 - a) * pos[k] + a * pos[k + 1]
        q = (1 - a) * quat[k] + a * quat[k + 1]
        q = q / np.linalg.norm(q)
        x, y, z, w = q
        return p, quat_wxyz_to_matrix(np.array([w, x, y, z]))

    # ----------------------------------------------------------- measurements

    def measurements(self, tag_id: int | None = None, use_range: bool = True, time_key: str = "image_ts_ns") -> list[Measurement]:
        """Measurements for one tag (or the first seen), with the camera pose at the image timestamp."""
        intr = self.intrinsics
        arrays = self._pose_arrays()
        t0 = self.camera[0][time_key] if self.camera else 0
        out: list[Measurement] = []
        for rec in self.camera:
            tags = rec.get("tags") or []
            if tag_id is not None:
                tags = [g for g in tags if g["id"] == tag_id]
            if not tags:
                continue
            g = tags[0]
            pose = self.camera_pose_at(int(rec[time_key]), arrays)
            if pose is None:
                continue
            corners = np.asarray(g["corners"], float)
            centre = quad_centre(corners)                     # diagonal intersection = image of the 3D centre
            rng = None
            if use_range and g.get("t_cam") is not None:
                rng = float(np.linalg.norm(g["t_cam"]))
            out.append(Measurement(t=(rec[time_key] - t0) / 1e9, cam_pos=pose[0], cam_R=pose[1], pixel=centre, range_m=rng))
        return out

    # ----------------------------------------------------------- corrections

    def rescale_tag_size(self, tag_size_m: float) -> float:
        """The PnP translation scales linearly with the assumed tag size. If the stream logged the
        tags with a wrong size (camera_info.json: tag_size_m), scale every t_cam by true/logged.
        Returns the factor applied (1.0 when nothing is known about the logged size)."""
        logged = float(self.camera_info.get("tag_size_m") or 0.0)
        if logged <= 0 or tag_size_m <= 0:
            return 1.0
        k = tag_size_m / logged
        if abs(k - 1.0) > 1e-9:
            for r in self.camera:
                for g in r.get("tags") or []:
                    if g.get("t_cam") is not None:
                        g["t_cam"] = [float(v) * k for v in g["t_cam"]]
            self.camera_info["tag_size_m"] = tag_size_m
        return k

    def recompute_camera_poses(self, fk: Any, body: str, t_body_cam: np.ndarray, R_body_cam: np.ndarray) -> int:
        """Replace cam_pos / cam_quat_xyzw in every state tick by FK(q) composed with the given
        hand-eye offset, so a session can be evaluated with a calibration made after it was logged."""
        from eih.frames import compose, matrix_to_quat_xyzw

        n = 0
        for r in self.state:
            q = r.get("q")
            if q is None:
                continue
            pb, Rb = fk.body_pose(np.asarray(q[:6], float), body)
            c, R = compose(pb, Rb, t_body_cam, R_body_cam)
            r["cam_pos"] = c.tolist()
            r["cam_quat_xyzw"] = matrix_to_quat_xyzw(R).tolist()
            n += 1
        return n

    # ----------------------------------------------------------- time windows

    def window(self, t0_ns: int | None, t1_ns: int | None) -> "Session":
        """Copy of the session with the camera records (and state ticks, with a 1 s guard band for
        pose interpolation) limited to [t0_ns, t1_ns] on the Jetson clock (host_ts_ns)."""
        lo = -1 if t0_ns is None else int(t0_ns)
        hi = 1 << 62 if t1_ns is None else int(t1_ns)
        guard = 1_000_000_000
        cam = [r for r in self.camera if lo <= int(r["host_ts_ns"]) <= hi]
        state = [r for r in self.state if lo - guard <= int(r["host_ts_ns"]) <= hi + guard]
        return Session(self.path, state, cam, self.camera_info, self.truth)

    def mode_segments(self) -> list[tuple[str, int, int]]:
        """(mode, start_ns, end_ns) for every mode interval in events.jsonl, in order."""
        ev = _read_jsonl(self.path / "events.jsonl") if (self.path / "events.jsonl").exists() else []
        modes = [(str(e["msg"]).split(" ")[0], int(e["host_ts_ns"])) for e in ev if e.get("kind") == "mode"]
        end = int(self.state[-1]["host_ts_ns"]) if self.state else 1 << 62
        out = []
        for k, (m, t) in enumerate(modes):
            out.append((m, t, modes[k + 1][1] if k + 1 < len(modes) else end))
        return out

    def tag_ids(self) -> list[int]:
        return sorted({g["id"] for r in self.camera for g in (r.get("tags") or [])})

    def summary(self) -> str:
        n_tag = sum(1 for r in self.camera if r.get("tags"))
        return (f"{self.path.name}: {len(self.state)} state ticks, {len(self.camera)} frames, {n_tag} with tags "
                f"(ids {self.tag_ids()}), truth: {'yes' if self.truth else 'no'}")
