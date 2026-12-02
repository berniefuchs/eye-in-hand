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

Ground truth: fingertips (grasp_site, model tool centre) on the tag centre in float mode, two probes:
21:38:37-21:39:14 (37 s still) **[-0.0971, -0.5505, 0.1238]** and 21:45:41-21:48:50 (189 s still)
**[-0.0917, -0.5507, 0.1247]**; 5.4 mm apart (repeatability), mean [-0.0944, -0.5506, 0.1243].
Tag measured 157 x 157 mm after the session (stream ran with 0.16): all numbers below use
`--tag-size 0.157` (PnP ranges x 0.98125) and `--recompute-cam-pose` with the calibration redone
at 0.157 m (t_body_cam [0.0188, -0.0612, 0.1109], rpy [0.3622, -0.0227, -3.0898]; residual median
3.4 mm, max 9.9 mm, 1.25 deg RMS; tag at [-0.1114, -0.5595, 0.1337] by the calibration).

## Final errors vs probe 1, initial estimate truth + [0.2, 0.15, -0.1] (0.27 m), tol 1 cm

With range (bearing + PnP range):

| condition | observer | LS observer | EKF |
|---|---|---|---|
| static  | 23.9 mm | 23.8 mm | 23.9 mm |
| lateral | 25.2 | 23.0 | 24.2 |
| radial  | 24.3 | 23.7 | 24.4 |
| active  | 25.9 | 24.5 | 26.3 |

All estimators and conditions agree with each other to ~2 mm at [-0.108, -0.563, 0.142]. The ~24 mm
against the probe (-11, -12, +18 mm) is a systematic offset of the vision chain. The range itself is
right (PnP z 0.4098 m vs stereo 0.4078 m in the static window after the size correction), so it is
the hand-eye translation (weakly observable from one tag place and 20 deg of wrist rotation, 3-10 mm
per-frame residuals) and/or the fingertip model, not estimator error.

Bearing only (no range), final error vs probe 1:

| condition | observer | LS observer | EKF |
|---|---|---|---|
| static  | 128 mm | 129 mm | 161 mm |
| lateral | 130 | 67 | 163 |
| radial  | 129 | 119 | 155 |
| active  | 134 | 39 | 80 |

Ordering as predicted (active < lateral < radial ~ static) but no bearing-only run converged: the
sweeps were 6-9 cm over 8-20 s against a 0.27 m initial error. The gradient observer with the
simulation gains barely leaves the initial line of sight in that time. A 60 s active run at the full
0.15 m amplitude is the missing experiment.

## Camera noise (static window, 655 frames)

PnP z 0.4176 m (0.4098 m at 0.157), sd 0.26 mm; stereo (ULTRA) z 0.4078 m, sd 2.5 mm.
Pixel centre jitter sd 0.18 px (x), 0.16 px (y); mean reprojection error 1.0 px.
(sigma_px = 1.0 in experiments.yaml is conservative.)

## Lessons

- One camera open per boot still holds (SDK 5.6). The stream was lost once to a SIGUSR1 sent via
  `pgrep -f` (the tmux shell wrapper matched and died, taking the stream): use `kill -USR1 $(cat run/cam.pid)`.
- The supervisor's trajectory preview shares the FK object with the tick loop: a few hold ticks during a
  preview log a wrong cam_pos (up to 26 mm). Harmless for the runs; fix by giving the preview its own FK.
- The 4x4 ArUco dictionary produced spurious ids 17 and 37 from clutter; everything filters by tag id.


# Bench run 2 (same evening, after a reboot): 60 s per condition

Sessions: arm `data/arm_20261201_215757`, camera `data/cam_20261201_215634` (tag size 0.157 in the
stream, calibration at 0.157 loaded by the supervisor, so no offline corrections). Hand-placed pose,
camera ~0.47 m from the tag. Runs: static (hold 21:58:52-21:59:52), lateral `sweep_j1_long`
(base +-0.4 rad at 0.2 Hz, 12 cycles, tag across pixel x 561..1529), active (gaze controller, 0.12 m,
0.2 Hz, qdot <= 0.6 rad/s, tag within 34 px of centre, 1495 commands, 1486 with the tag seen).
Probe 3 for this placement, after all touches (22:25:55-22:27:05, six still windows within 3 mm):
**[-0.0907, -0.5501, 0.1250]**; 1 mm from probe 2 and 6 mm (x) from probe 1.

With range, error vs probe 1 ([-0.0971, -0.5505, 0.1238]):

| condition | observer | LS observer | EKF |
|---|---|---|---|
| static 60 s  | 23.3 mm | 23.2 mm | 23.3 mm |
| lateral 60 s | 27.5 | 24.4 | 24.6 |
| active 60 s  | 20.9 | 22.8 | 21.6 |

Bearing only, error vs the vision chain's own tag position ([-0.1122, -0.5631, 0.1362], the with-range
static estimate), i.e. convergence of the bearing-only estimate, free of the calibration offset:

| condition | observer | LS observer | EKF |
|---|---|---|---|
| static 60 s  | 115 mm, never | 117 mm, never | 140 mm, never |
| lateral 60 s | 86 mm, never | 32 mm, never | 26 mm, never |
| active 60 s  | 98 mm, never | **2.6 mm, converged (<1 cm) at 18.2 s** | 25 mm, never |

Headline: with bearings only, the active (gaze-constrained lateral) run is the only one where an
estimator converges, the LS observer in 18 s to 3 mm; the scripted lateral sweep of the same
duration and similar travel gets to 3 cm, static stays on the initial line of sight. The gradient
observer with the default gains is too slow for bearing-only use on 60 s of real data (gain tuning
needed, see eval_session defaults).

## Visual validation of the estimate (22:21 and 22:23)

The arm was driven by IK (`scripts/make_reach_trajectory.py`, `reach_point_flat`) with the closed
fingertips to the with-range estimate [-0.1122, -0.5631, 0.1362] minus 15 mm along +y, gripper
horizontal, gravity sag pre-compensated. By the encoders the tips stood at [-0.1129, -0.5529, 0.1393].
Bernhard's observation: the tips touched the tag surface exactly, and sat "a few cm to the right and
above" the tag centre. So the probed plane is right (the estimate is ~12 mm behind the surface) and
the lateral offset of the vision chain (~16 mm sideways, ~16 mm up) was confirmed by eye.
A second approach along the same trajectory reproduced the touch (encoder difference < 1 mm).

## Run 2 final numbers vs probe 3 ([-0.0907, -0.5501, 0.1250])

With range:

| condition | observer | LS observer | EKF |
|---|---|---|---|
| static 60 s  | 27.5 mm | 27.5 mm | 27.5 mm |
| lateral 60 s | 31.0 | 27.7 | 28.4 |
| active 60 s  | 26.6 | 27.4 | 27.4 |

Bearing only:

| condition | observer | LS observer | EKF |
|---|---|---|---|
| static 60 s  | 118 mm | 120 mm | 147 mm |
| lateral 60 s | 90 | 49 | 44 |
| active 60 s  | 102 | 26 | 30 |

The bearing-only active LS estimate (26 mm from the probe) is as close to the probe as every
with-range estimate (27 mm): bearings plus active motion recover the range information fully,
and what is left is the common 27 mm calibration offset, confirmed by eye (tips on the plane,
~16 mm sideways and up). Repeated IK touches reproduced the point to 1 mm.

# Excitation sweep (third boot, 22:42-22:48)

Sessions: arm `data/arm_20261201_224200`, camera `data/cam_20261201_224015`. Same board and probe 3
as run 2; hand-placed pose, camera 0.43 m from the tag at the start (the gaze controller's null-space
motion drifted the camera up to 0.48 m over the three runs). Four 60 s runs, bearing-only evaluation
against the vision chain's own point (with-range LS estimate of the 12 cm run, [-0.1131, -0.5641, 0.1272]),
initial error 0.27 m, tol 1 cm:

| run | observer | LS observer | EKF | LS with range vs probe 3 |
|---|---|---|---|---|
| active 3 cm, 0.2 Hz  | 110 mm, never | 30 mm, never | 69 mm, never | 28 mm |
| active 6 cm, 0.2 Hz  | 97 mm, never | 14 mm, never | 32 mm, never | 29 mm |
| active 12 cm, 0.2 Hz | 65 mm, never | **2 mm, converged at 21 s** | 8 mm, converged at 60 s | 27 mm |
| radial 8 cm, 15 cycles | 65 mm, never | 98 mm, never | 86 mm, never | 30 mm |

LS observer bearing-only error (mm) over time:

| run | 10 s | 20 s | 30 s | 45 s | 60 s |
|---|---|---|---|---|---|
| active 3 cm  | 85 | 59 | 48 | 41 | 30 |
| active 6 cm  | 44 | 20 | 15 | 13 | 14 |
| active 12 cm | 30 | 13 | 8 | 3 | 2 |
| radial       | 73 | 81 | 90 | 98 | 98 |

Reading: the decay rate scales with the excitation (amplitude over range): doubling the amplitude
roughly halves the error at every time, consistent with the persistency-of-excitation bound
(V_dot <= -k |P e|^2, with the line-of-sight rotation setting how much of e is seen). Radial motion
of comparable size, which does not rotate the line of sight, gives no convergence at all; the LS
estimate even drifts away (98 mm) because the along-ray direction is unobservable. The with-range
numbers are flat at ~28 mm in every run: the calibration offset again.

# Second placement (22:51-22:55, same boot as the sweep)

Board moved to ~0.67 m from the camera (tag low in the image, pixel (1053, 800)). Static 60 s in hold,
22:51:13-22:52:14, 1615 frames: with-range estimate **[-0.1281, -0.8054, 0.1476]** (LS and EKF agree to 0.1 mm).
Probe: the arm could not quite reach (joint limits); fingertips held 53 s at [-0.076, -0.7845, 0.136],
reported "exactly 5 mm in front of the middle" -> tag centre ~ **[-0.076, -0.7895, 0.136]**.
Offset estimate - probe: (-52, -16, +12) mm, 56 mm, vs (-22, -13, +11) mm = 27 mm at placement 1
(0.43 m). The offset grows with range: not a pure hand-eye translation (constant magnitude) but
mostly rotation/scale in the vision chain, see the camera-frame decomposition in the evaluation notes.

# Third placement (fourth boot, 23:04-23:08), reachable

Sessions: arm `data/arm_20261201_230401`, camera `data/cam_20261201_230*`. Tag 0.56 m from the camera.
Static 60 s in hold 23:04:41-23:05:41 (1288 frames): with-range estimate **[-0.1089, -0.6959, 0.1348]**.
Probe 23:06:49-23:06:57 (7 s still, gentle): **[-0.0707, -0.6841, 0.1357]**.
Offset estimate - probe (-38, -12, -1) mm = 40 mm.

## Offset vs range, all three placements (estimate - probe, in the camera frame)

| placement | range | total | transverse | along-axis |
|---|---|---|---|---|
| 1 | 0.46 m | 27 mm | 25 mm (3.1 deg) | +11 mm (+2.5 %) |
| 3 | 0.55 m | 40 mm | 37 mm (3.9 deg) | +15 mm (+2.7 %) |
| 2 | 0.68 m | 56 mm | 53 mm (4.5 deg) | +16 mm (+2.3 %) |

The offset grows with range, roughly linearly: consistent with an angular (hand-eye rotation / camera
tilt) error of a few degrees plus a ~2.4 % range scale, not with a fixed hand-eye translation. Placement
2 was probed at the arm's reach limit and is the least certain probe.

# Correction (2026-12-01 late): tag centre = diagonal intersection

The corner centroid is not the image of the tag centre under perspective; the diagonal intersection is
(checked against the PnP-projected centre: 0.7 px median vs 10-25 px for the centroid; the bench view is
~20 deg off the tag normal). All evaluations were redone with it (eih.tags.quad_centre; session loader,
synthetic camera, gaze controller). Static with-range estimates move by <= 4 mm (placement 1: 26.7 mm from
probe 3, placement 3: 40.1, placement 2: 55.5). Bearing-only (vs the with-range point of the same session):

| run | LS observer | EKF | gradient | LS vs probe 3 |
|---|---|---|---|---|
| static 60 s | 120 mm | 138 | 114 | 130 |
| radial 60 s | 71 | 60 | 61 | 65 |
| scripted lateral 60 s | 82 (13 mm at 10 s, then drifts) | 76 | 81 | 94 |
| active 3 cm | 38 | 71 | 109 | |
| active 6 cm | 22 | 40 | 96 | |
| active 12 cm (sweep) | 5.8, <1 cm at 46 s | 6.1, <1 cm at 60 s | 66 | 23 |
| active 12 cm (run 2) | 12 | 34 | 98 | 24 |

The scripted lateral sweep got worse with the correct centre (was 32 mm): with the biased centroid the
bearings happened to rotate more at the sweep ends and partly cancelled a calibration error. The sweep
rotates the camera +-23 deg (vs +-7 deg for the gaze-constrained active sweep), so a hand-eye rotation
error biases its triangulated depth; hypothesis to test in simulation (inject a 3 deg hand-eye error).
