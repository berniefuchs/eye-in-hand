"""Hand-eye calibration: flange-to-camera transform from paired flange poses and tag poses (AX = XB).

For each image i the arm gives the flange pose A_i (base <- flange, from forward
kinematics) and the detector gives the tag pose B_i (camera <- tag, from the
AprilTag pose solve). With the unknown X (flange <- camera) and the fixed tag,
base <- tag = A_i X B_i is the same for all i, so for any pair (i, j):

    A_i X B_i = A_j X B_j   ->   (A_j^-1 A_i) X = X (B_j B_i^-1),

the classic AX = XB. Rotation first (Park & Martin 1994: least squares on the
rotation log vectors), then translation by linear least squares. The residual of
base <- tag over all images is the quality figure: it should be a few millimetres.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from eih.frames import compose, matrix_to_quat_xyzw, quat_wxyz_to_matrix


def _log_so3(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4); Ti[:3, :3] = R.T; Ti[:3, 3] = -R.T @ t
    return Ti


def _T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = np.asarray(t, float)
    return T


@dataclass
class HandEyeResult:
    R: np.ndarray                 # flange <- camera rotation
    t: np.ndarray                 # flange <- camera translation (m)
    rpy: np.ndarray               # roll, pitch, yaw of R (rad), for configs/arm.yaml
    n_pairs: int
    tag_in_base: np.ndarray       # mean tag position in the base frame (m)
    residual_mm: np.ndarray       # per-image distance of base<-tag position from the mean (mm)
    rot_residual_deg: float       # RMS rotation residual of the AX = XB pairs (deg)


def solve_hand_eye(flange_T: list[np.ndarray], tag_T: list[np.ndarray], min_angle_deg: float = 5.0) -> HandEyeResult:
    """flange_T[i]: 4x4 base<-flange; tag_T[i]: 4x4 camera<-tag. Returns X = flange<-camera."""
    n = len(flange_T)
    if n < 3:
        raise ValueError("need at least 3 poses")
    A, B = [], []
    for i in range(n):
        for j in range(i + 1, n):
            Aij = _inv(flange_T[j]) @ flange_T[i]
            Bij = tag_T[j] @ _inv(tag_T[i])
            if np.degrees(np.linalg.norm(_log_so3(Aij[:3, :3]))) < min_angle_deg:
                continue                                   # too little rotation: no information on R
            A.append(Aij); B.append(Bij)
    if len(A) < 2:
        raise ValueError("not enough pairs with rotation; vary the wrist orientation between poses")
    # rotation (Park & Martin): M = sum beta alpha^T, R = (M^T M)^-1/2 M^T
    M = np.zeros((3, 3))
    for Aij, Bij in zip(A, B):
        M += np.outer(_log_so3(Bij[:3, :3]), _log_so3(Aij[:3, :3]))
    w, V = np.linalg.eigh(M.T @ M)
    R = V @ np.diag(1 / np.sqrt(np.clip(w, 1e-12, None))) @ V.T @ M.T
    U, _, Vt = np.linalg.svd(R); R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1; R = U @ Vt
    # translation: (R_A - I) t = R t_B - t_A, stacked
    C = np.vstack([Aij[:3, :3] - np.eye(3) for Aij in A])
    d = np.concatenate([R @ Bij[:3, 3] - Aij[:3, 3] for Aij, Bij in zip(A, B)])
    t, *_ = np.linalg.lstsq(C, d, rcond=None)
    X = _T(R, t)
    tags = np.array([(F @ X @ Bt)[:3, 3] for F, Bt in zip(flange_T, tag_T)])
    mean = tags.mean(axis=0)
    rot_res = [np.degrees(np.linalg.norm(_log_so3((Aij[:3, :3] @ R) @ (R @ Bij[:3, :3]).T))) for Aij, Bij in zip(A, B)]
    from eih.frames import rpy_to_matrix  # noqa: F401  (documented pairing with configs/arm.yaml)
    rpy = _rpy_from_matrix(R)
    return HandEyeResult(R=R, t=t, rpy=rpy, n_pairs=len(A), tag_in_base=mean,
                         residual_mm=np.linalg.norm(tags - mean, axis=1) * 1000, rot_residual_deg=float(np.sqrt(np.mean(np.square(rot_res)))))


def _rpy_from_matrix(R: np.ndarray) -> np.ndarray:
    """Inverse of eih.frames.rpy_to_matrix (R = Rz(yaw) Ry(pitch) Rx(roll))."""
    pitch = -np.arcsin(np.clip(R[2, 0], -1, 1))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def tag_T_from_record(rec: dict) -> np.ndarray | None:
    """camera<-tag 4x4 from a camera.jsonl tag record (t_cam, q_cam_xyzw)."""
    if rec.get("t_cam") is None or rec.get("q_cam_xyzw") is None:
        return None
    x, y, z, w = rec["q_cam_xyzw"]
    return _T(quat_wxyz_to_matrix([w, x, y, z]), rec["t_cam"])
