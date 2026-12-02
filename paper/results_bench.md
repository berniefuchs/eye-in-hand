# Bench results, 2026-12-01 (first real session)

Sessions on the Jetson: arm `data/arm_20261201_212435` (supervisor, calibrated camera offset),
camera `data/cam_20261201_211413` (ZED X Nano, HD1200, ArUco 4x4 id 1, 16 cm, depth ULTRA, ~16 fps).
Hand-eye calibration from `data/arm_20261201_211712` (calib_poses, 11 still frames,
tag residual median 3.7 mm, max 7.9 mm, 1.1 deg RMS) -> configs/arm.yaml.

Pose: hand-placed, folded arm (shoulder at its lower limit), camera ~0.42 m from the tag, tag centred.

| condition | segment | motion | frames |
|---|---|---|---|
| static | hold 21:27:30-21:28:01 | none | 655 |
| lateral | scripted:1, sweep_j1_wide | base joint +-0.2 rad, 9 cm sideways, 8 s | 163 |
| radial | scripted:2, reach_axis_folded | 6 cm along the optical axis, twice, 8 s | 167 |
| active | active:1, gaze_controller (experiments_bench: 6 cm, 0.2 Hz, qdot <= 0.4) | tag held within 43 px of centre, 6 cm sweep, 20 s | 424 |

Ground truth: fingertips (grasp_site) on the tag centre in float mode, 21:38:37-21:39:14 (36.8 s still):
**p_probe = [-0.0971, -0.5505, 0.1238] m**. Approach windows scatter within ~5 mm.
Calibration solve put the tag at [-0.1128, -0.5644, 0.1323] (same vision chain as the estimators).

## Final errors, initial estimate truth + [0.2, 0.15, -0.1] (0.27 m), tol 1 cm

With range (bearing + PnP range), error vs probe / vs calibration tag position:

| condition | observer | LS observer | EKF |
|---|---|---|---|
| static  | 26.6 / 9.0 mm | 26.4 / 9.0 mm | 26.6 / 9.0 mm |
| lateral | 27.2 / 10.1 | 25.1 / 9.4 | 26.7 / 9.2 |
| radial  | 26.7 / 10.2 | 25.6 / 11.2 | 27.0 / 9.0 |
| active  | 28.7 / 11.6 | 27.2 / 9.9 | 29.1 / 13.2 |

All estimators and conditions agree with each other to ~2 mm at [-0.109, -0.568, 0.141]; the 26 mm
against the probe is a systematic offset of the vision chain (hand-eye translation, tag size,
fingertip model), not estimator error.

Bearing only (no range), final error vs probe:

| condition | observer | LS observer | EKF |
|---|---|---|---|
| static  | 130 mm | 130 mm | 162 mm |
| lateral | 131 | 69 | 164 |
| radial  | 130 | 120 | 156 |
| active  | 134 | 36 | 79 |

Ordering as predicted (active < lateral < radial ~ static) but no bearing-only run converged: the
sweeps were 6-9 cm over 8-20 s against a 0.27 m initial error. The gradient observer with the
simulation gains barely leaves the initial line of sight in that time.

## Camera noise (static window, 655 frames)

PnP z 0.4176 m, sd 0.26 mm; stereo (ULTRA) z 0.4078 m, sd 2.5 mm; stereo - PnP = -9.8 mm.
Pixel centre jitter sd 0.18 px (x), 0.16 px (y); mean reprojection error 1.0 px.
(sigma_px = 1.0 in experiments.yaml is conservative.)
