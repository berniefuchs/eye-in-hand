# Arm supervisor: how the YAM is operated

One process owns the arm: `scripts/arm_supervisor.py`. It builds i2rt's robot
object (real or MuJoCo simulation), runs a 50 Hz tick that asks the current
*mode* for a joint target, passes it through the *safety filter*, sends it to
i2rt, and logs everything. Other scripts talk to it through a Unix socket with
`scripts/arm_client.py`.

Modes are joint-position targets only; nothing here commands torque. The
project rule stays: position/velocity commands, no torque control.

## Authority model

| who | can do |
|---|---|
| operator at the terminal UI | unlock/lock modes (H F S A P, or answer the prompt when pressing a locked mode's key), enter any unlocked mode, load+preview a trajectory (l), hold (SPACE), quit (q: park then off, or off here) |
| `arm_client.py` (Claude over SSH, scripts) | status, load/preview trajectories, enter **unlocked** modes, stream velocities in active mode |
| nobody over the socket | unlock a mode, quit, change limits |

`hold` is always allowed. Every refusal is logged. On the real arm the
supervisor refuses to start without `--i-am-at-the-bench`, and `--unlock` is
accepted only with `--sim`.

## Modes

| mode | what the arm does | leaves it when |
|---|---|---|
| hold | PD hold of the pose at entry (i2rt `command_joint_pos`) | operator/client request |
| float | gravity compensation only (i2rt grav-comp idle); guide it by hand; also for gripper-tip probing | request; any other mode re-holds at the current pose first |
| scripted | min-jerk interpolation through the waypoints of a loaded YAML trajectory (see `configs/trajectories/`) | finished -> hold; request |
| active | an external controller streams joint velocities (`velocity` command); integrated at tick rate | watchdog: no command for `watchdog_s` (0.25 s, 1 s grace after entry) -> hold |
| park | scripted move to `park_pose` (default: the pose found at startup) | finished -> hold |

Quit: `q` then `p` parks, then does a *soft landing*: the arm joints' hold
gains **and the gravity-compensation factor** ramp to zero over
`soft_landing_s` (3 s) while the tick keeps holding, so the support takes the
arm's weight gradually (measured 2026-11-22: i2rt's feedforward lifts the parked
arm about 1 degree off its support, so ramping only the gains did nothing); then `settle_s` of zero torque, the resting pose is
read and logged (`rest_pose` event, also printed at exit), and the motors go
off. `q` then `s` does the soft landing from wherever the arm is (only sensible
on a support). `q` then `y` switches the motors off immediately (the arm drops
if it is not on its support). In simulation the soft landing is float mode for
the same duration. The gripper gains are never ramped.

UI details: a refused key shows its reason in a highlighted line (red) under the
status block; pressing a locked mode's key asks for the uppercase key to unlock
and enter in one go; `l` lists `configs/trajectories/*.yaml`, a digit loads one
and shows the preview verdict (CLEAN / NOT CLEAN with the intervention counts)
inline; the `err (deg)` row is measured minus commanded angle per joint (hold
sag, tracking lag). Trajectories meant only for testing the safety filter live
in `configs/trajectories/unsafe/`, which the picker does not list.

## Safety filter (`eih/arm_safety.py`)

Applied to every target, every tick, in this order:
1. joint limits = model range minus `joint_limit_margin_rad`; a joint that already sits outside the band may stay there but not move further out (the parked YAM sits exactly on the lower range of joints 2 and 3);
2. maximum change per tick (`max_step_rad`) and maximum joint velocity (`max_joint_vel_rad_s`);
3. workspace box for the grasp site, checked with MuJoCo forward kinematics on i2rt's own model; a violating target is refused and the arm holds where it is.

The gripper value passes through untouched. All limits live in `configs/arm.yaml`.

## Logs

`data/arm_<timestamp>[_sim]/state.jsonl` (one line per tick: Jetson time,
mode, q, commanded q, grasp-site position, safety events) and `events.jsonl`
(mode changes, unlocks, refusals, loads, previews, errors, signals). Same
clock and conventions as the camera logs.

## Running

Simulation on the laptop (WSL, venv with i2rt + MuJoCo, see SETUP.md):

```bash
python scripts/arm_supervisor.py --sim --viewer                       # UI in this terminal + MuJoCo window
python scripts/arm_supervisor.py --sim --no-ui --unlock float,scripted  # headless, for automated tests
```

Real arm on the Jetson, in tmux, with a person at the bench:

```bash
sudo ip link set can_yam up type can bitrate 1000000  # once per boot/replug (sudoers rule allows it)
python scripts/arm_supervisor.py --i-am-at-the-bench
```

Client, from any other shell (or over SSH):

```bash
python scripts/arm_client.py status
python scripts/arm_client.py load configs/trajectories/wiggle_j2.yaml
python scripts/arm_client.py preview            # safety report for the loaded trajectory, sends nothing (the UI's l key does load+preview)
python scripts/arm_client.py mode scripted      # only if the operator pressed S
python scripts/arm_client.py hold
```

In the MuJoCo viewer, double-click a link, then Ctrl + right-drag applies a
force (Ctrl + left-drag a torque); in float mode the simulated arm yields and
settles (simulated joint damping `sim_joint_damping` stands in for real
friction), in hold it does not react. Simulation-only artifact: the gripper
slide is not held in float and drifts closed; the real gripper stays put.

## Simulation start pose and replay

`supervisor.sim_start_pose` in `configs/arm.yaml` teleports the simulated YAM
to the real arm's parked pose at start, so previews and the workspace-box check
match the real arm (`--sim-start-zero` restores all-zero joints). Verified
2026-11-22: the simulated grasp-site position at that pose equals the one the
real supervisor computed from the encoders.

`scripts/arm_replay.py data/<session>` plays a recorded session's measured
joint angles back in the MuJoCo viewer at recorded speed (`--speed`, `--loop`)
and prints per-mode statistics; `--no-viewer` prints only the statistics. Real
sessions are copied from the Jetson with
`rsync -az jetson-hotspot:eye-in-hand/data/ data/jetson/`.

## Evaluation after a session

From `state.jsonl`: tracking error (q vs q_cmd), peak joint velocity, drift
in hold and float, tick jitter, safety interventions per mode. The
`preview` report gives the same numbers for a trajectory before it runs.

## Tests

`pytest tests/` covers the safety filter, trajectory sampling, the UI key
handling and the socket authority check. `scripts/arm_supervisor.py --sim
--no-ui --unlock ...` plus `arm_client.py` is the integration test; it was
run on 2026-11-22 (refusals, float, scripted, active watchdog, bad trajectory
clamped, SIGTERM shutdown).

## Camera stream and the shared timeline

`scripts/camera_stream.py` is a separate process (it never touches the arm):
ZED X Nano frames -> AprilTag detections -> `camera.jsonl` in the **supervisor's
session folder** when the supervisor is running (it asks the socket), else in
`data/cam_<timestamp>/`. Each line carries the Jetson receive time, the ZED
image timestamp, detector latency and per tag the translation and rotation in
the optical frame. `camera_info.json` holds the intrinsics and tag settings.
`--source fake` is a synthetic moving tag for tests on the laptop.

On the Jetson, start the stream **once per boot** in its own tmux pane and leave
it running for the whole session (SETUP.md: the second camera open per boot
panics the capture coprocessor on the current SDK/driver). Stop it with Ctrl-C
only when you are done for the day.

The supervisor logs the camera pose from forward kinematics every tick
(`cam_pos`, `cam_quat_xyzw` in `state.jsonl`), using `camera:` in
`configs/arm.yaml`: body `gripper` (the wrist flange) plus a PLACEHOLDER
flange-to-camera transform until the mount exists.

Viewer choice: on the laptop use the **native viewer**, `.venv/bin/rerun --connect
rerun+http://127.0.0.1:9876/proxy` (a WSLg window; no memory cap, GPU rendering).
The browser viewer runs as WebAssembly with a ~2 GiB cap and chokes on the link
meshes at high rates ("Reached memory limit", latency climbing); it is the route
over SSH from the Jetson, where `rerun.twin_rate_hz` (20) and `rerun.meshes: false`
(stick figure) in `configs/arm.yaml` keep it light.

rerun: `arm_supervisor.py --rerun` serves the viewer (3D arm from the MuJoCo
meshes, joint and hold-error plots, camera frustum, grasp site) and
`camera_stream.py --rerun` joins the same recording (image with detections in
the frustum, tag points in 3D, latency plots). Forward ports 9090 and 9876 and
open the URL the supervisor prints. Without a supervisor the camera stream
serves its own viewer.

Tags without a printer: `python scripts/make_tag.py --id 7 --px 700` writes a
tag36h11 PNG; show it full-screen, measure the black square's edge, set
`tags.size_m` in `configs/default.yaml`.

## Estimation pipeline (simulated and real sessions alike)

- `eih/estimators.py`: measurement model (pixel -> bearing, size -> range), the
  gradient line-of-sight observer, the least-squares observer with bounded-gain
  forgetting, the EKF baseline, and `synthesize` for unit tests. Derivations and
  the Lyapunov arguments are in the module docstring.
- `eih/sim_camera.py`: synthetic camera projecting a known tag through the FK
  camera pose and the Nano's intrinsics, with pixel noise and visibility.
- `scripts/sim_camera_from_session.py <session> --tag-pos x y z`: writes
  `camera.jsonl`, `camera_info.json` and `truth.json` for a session from its
  logged camera poses, i.e. what the camera would have seen.
- `eih/session.py`: `Session.load(dir).measurements()` joins `state.jsonl` and
  `camera.jsonl` (camera pose interpolated at the image timestamp).
- `scripts/eval_session.py <session> [--bearing-only]`: runs all estimators,
  prints final error, time to converge and the EKF's NEES against `truth.json`
  or `--truth`.

First simulated result (2026-11-23, `sweep_j1` from the parked pose, 1 px noise):
with range all three converge (least-squares observer in 2.5 s); bearing-only
none do, because a base-joint sweep from the folded pose moves the camera only
5 cm at 0.5 m: experiments need an extended start pose for real parallax.

## Simulated experiments (`scripts/sim_experiment.py`)

`configs/experiments.yaml` defines the extended start pose `[0, 2.2, 1.8, 0, 0, 0]`
(camera 0.57 m out, 0.22 m up, looking forward-down at a tag 0.45 m ahead on the
table), the conditions (static hold, lateral `sweep_j1_wide`, radial `reach_j2j3`),
the pixel noise, the initial-error magnitude and the number of seeds. The camera
path is produced by the same trajectory sampler, safety filter and FK the
supervisor uses (kinematic fast path); `--sessions` additionally records one real
supervisor session per condition (replay with `arm_replay.py`, view with
`--sim --viewer --sim-start-pose ...`). Outputs: `data/sim_results/<ts>/results.md`,
`results.json`, `camera_paths.png`, `convergence.png`.

Result 2026-11-23 (20 seeds, 1 px noise, 25 cm initial error): with range every
estimator converges in every condition (EKF 1.4 s, least-squares observer 1.9 s,
gradient observer 2.5 s to 1 cm; EKF NEES 1.0). Bearing-only, a static camera
and a radial motion leave the range unobservable (all ~12 cm error = the
along-ray part of the initial error); only the lateral sweep (23 cm across the
line of sight) makes progress: least-squares observer ~1.7 cm, EKF ~6 cm with
NEES > 400 (overconfident), gradient observer too slow in 12 s.

## Gaze controller and the active condition

`eih/gaze.py`: gaze law (centre the tag: w = k (-e_y, +e_x, 0) in the camera frame,
plus a feedforward from the measured range that cancels the parallax drift of the
sweep), sinusoidal excitation across the line of sight solved inside the null
space of the gaze task (task-priority redundancy resolution: qdot = qdot_1 +
(J_v N_1)^+ (v_des - J_v qdot_1)), damped pseudo-inverses, joint-velocity clamp.
Camera Jacobians come from MuJoCo's body Jacobian at the camera point.

`scripts/gaze_controller.py` drives the supervisor's **active** mode over the
socket at 25 Hz: `--source sim-tag` synthesizes detections from the supervisor's
live camera pose (simulation), `--source camera` takes live detections from
`camera_stream.py` (Unix datagram socket `run/cam.sock.d`). It refuses unless
active is unlocked in the UI; stopping it returns the arm to hold (watchdog).

Result 2026-11-23 (20 seeds, 1 px noise, 25 cm initial error, bearing only):
the active sweep (26 cm across, tag within 7 px of centre) localizes to 5.8 mm
(least-squares observer, 80% within 1 cm) and 4.4 mm (EKF, 100%, NEES 6)
versus 16 mm / 51 mm for the scripted 23 cm sweep; static and radial stay at
~11 cm (unobservable range). With range all conditions converge to < 1 mm.

## Seeing the estimation in the twin (step 6)

`eih/rerun_arm.py` now also logs the true tag (black square), the observed tag as a
point in front of the camera frustum with its line of sight, each estimator's
running estimate as a coloured point with a line to the truth, the EKF's 1-sigma
ellipsoid, and `est/<name>/error_cm` plots. Two ways to use it:

- Offline, any session: `scripts/eval_session.py <session> --rerun` replays the
  recorded arm, the detections and the estimates on one timeline into a web viewer
  (`--rrd file.rrd` saves instead, `--speed 0` runs as fast as possible). Works for
  real sessions too (truth from `truth.json` or `--truth`).
- Live: `scripts/live_estimator.py` joins a running supervisor's rerun recording
  (start it with `--rerun`), takes detections from `camera_stream.py` or a synthetic
  tag, runs the three estimators and streams the estimates next to the moving arm.
  It never commands anything.

## Rendered-camera check (step 7)

`eih/render_camera.py` builds a MuJoCo scene from the arm model: lights, a table,
the tag36h11 tag as geometry (one thin box per bit cell on a white quiet-zone box;
textures are mangled at oblique angles by the software renderer), and a mocap
camera with the Nano's vertical field of view (MuJoCo cameras look along -z with
+y up, so R_mujoco = R_optical diag(1,-1,-1)). It renders offscreen (MUJOCO_GL=egl,
glfw as fallback) and runs the real pupil_apriltags detector on the image.

`scripts/render_check.py` sweeps distances x viewing angles x azimuths and
compares with the geometric camera. Result 2026-11-30 (8 cm tag, 1920x1200,
quad_decimate 2): detected in 100% of views up to 75 deg; corner error vs the
ideal projection 0.5 px median, 1.3 px p90 (0.3 px head-on, ~4 px at 65 deg);
range from the planar pose solve biased by -0.5 mm at 0.3 m to -2.2 mm at 0.8 m,
scatter 0.4-1.3 mm. So the synthetic camera's 1 px noise and 70 deg visibility
limit are conservative; the rendered numbers are a lower bound (no sensor noise,
blur or exposure effects), which the bench recording will complete.
Outputs: `data/render_check/<ts>/{results.md,summary.json,render_check.png,samples.png}`.

## Hand-eye calibration (bench procedure)

Tools: `configs/trajectories/goto_extended.yaml` (15 s move park -> extended pose),
`configs/trajectories/calib_poses.yaml` (44 s of wrist orientations with 1.5 s pauses),
`scripts/hand_eye.py <session> --still-only` (solves flange<-camera from the
session's joint log and tag poses; `--write` puts the result into
`configs/arm.yaml`). Verified in simulation 2026-11-30: with 1 px noise the solver
recovers the configured transform to 3 mm / 0.0 deg, tag residual 2 mm median.

1. Reboot (one camera session per boot). Start `camera_stream.py --rerun` once in
   tmux; start the supervisor (`--rerun` too) in another pane; open the viewer.
2. Load `goto_extended`, preview, unlock scripted, run it: the arm extends slowly.
3. Put the printed tag flat on the table where the camera looks, about 0.45 m
   ahead (centre it in the image in the viewer), note its size in `configs/default.yaml`.
4. Load `calib_poses`, preview, run; the camera keeps the tag in view while the
   wrist turns. Then park.
5. `python scripts/hand_eye.py data/arm_<session> --still-only` on the Jetson (or
   after rsync on the laptop): residual median of a few mm = good; `--write`.
