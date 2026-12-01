# eye-in-hand: project brief for Claude Code

MIT 2.165 term project, "Active eye-in-hand target localization" (Bernhard Fuchs).

## Goal

Estimate the 3D positions of AprilTag targets with one wrist camera on a robot
arm. The arm moves the camera actively (keeps the target centred, uses its
redundant joints to move the camera sideways) so the estimate converges faster.
Estimators: a standard EKF baseline and a non-linearizing nonlinear observer
(Slotine group). Camera motion comes from joint encoders + forward kinematics.
Validation: static vs scripted vs active camera motion, ground truth from ZED
stereo depth and from probing with the gripper tip. Output: a 5 to 10 page paper
in `paper/`.

## Hardware and versions

- Jetson Orin Nano 8GB Dev Kit (shared, Harvard Undergraduate Robotics Club).
  JetPack 7.2.1 / L4T 39.2.1 / Ubuntu 24.04 / CUDA 13.2.2 / system Python 3.12.
- ZED Link Duo GMSL2 card, driver 1.4.4; ZED SDK 5.5.x; pyzed from
  `/usr/local/zed/get_python_api.py`. ZED X Nano on the wrist (ours, select by
  serial), a larger club ZED on the other port.
- i2rt YAM 6-DoF arm + gripper, USB-CAN adapter, `can0` at 1 Mbit/s.
  Position/velocity commands only. No torque control, no firmware changes.
- Details, SSH hosts and the admin TODO table are in `SETUP.md`.

## Workflow (important)

- Claude Code runs in WSL on the laptop. Files are edited here and pushed to
  GitHub; the Jetson pulls them (`~/eye-in-hand`).
- Since 2026-11-19 Claude may SSH to the Jetson itself (`ssh jetson-hotspot`,
  key auth as `bernie`, never a password) to pull, run `setup.sh`, run camera
  and estimator scripts, and rsync data back. Arm scripts are different:
  **always ask Bernhard before running anything that can move the arm**, and
  only run it after an explicit yes for that specific run. When the laptop is
  not on the hotspot, fall back to giving commands and expected output.
- No sudo on the Jetson. Never suggest `apt upgrade` (L4T and ZED packages are
  on hold). Never touch system Python, `/opt/ros`, `/usr/local/zed` or club
  files. Everything of ours lives in `~/eye-in-hand` (isolated uv venv in
  `.venv`) and `~/i2rt`.
- pyzed and i2rt are not installed in WSL. Keep their imports inside functions
  so every file passes `python -m py_compile` here.
- Logs go to `data/` (gitignored), copied back with
  `rsync -avz jetson-hotspot:eye-in-hand/data/ ~/eye-in-hand-data/`.
- Rerun web viewer: ports 9090 (HTTP) and 9876 (gRPC), both forwarded over SSH.

## Safety

The arm may only move when someone is at the bench who can cut its power.
Any script that commands the arm must say so in its docstring and `--help`,
must start from an explicit confirmation flag, and must keep i2rt's motor
timeout enabled. Camera and estimator scripts must never import or call the
arm interface.

## Arm interface (see ARM.md)

The arm is operated only through `scripts/arm_supervisor.py` (one owner of the
CAN bus, modes hold/float/scripted/active/park, safety filter, logs) and
`scripts/arm_client.py` over `run/arm.sock`. Modes must be unlocked by the
operator in the supervisor's UI; the client can only enter unlocked modes.
Claude uses the client, never the robot object directly. Everything is tested
in simulation first (`--sim`, i2rt's MuJoCo model; laptop venv has i2rt+MuJoCo).

## Repo layout

```
eih/            camera.py (ZED), tags.py (AprilTags), config.py, frames.py,
                arm.py (i2rt robot), arm_safety.py (+FK), arm_modes.py, arm_supervisor.py, rerun_arm.py,
                estimators.py (observers + EKF), sim_camera.py, render_camera.py, session.py (log loader), gaze.py (active controller), hand_eye.py
configs/        default.yaml (camera, tags, arm channel), arm.yaml (supervisor limits), experiments.yaml, trajectories/
scripts/        camera_tag_test.py, camera_stream.py, make_tag.py, arm_supervisor.py, arm_client.py, arm_replay.py,
                sim_camera_from_session.py, eval_session.py (+--rerun replay), sim_experiment.py, gaze_controller.py, live_estimator.py, render_check.py, hand_eye.py
tools/          gs_usb/ (USB-CAN driver build), can/ (udev + sudoers)
tests/          pytest (safety filter, trajectories, UI keys)
data/           logs, frames, recordings (gitignored); run/ holds the socket (gitignored)
paper/          the write-up
setup.sh        idempotent Jetson setup (uv venv, pyzed, i2rt, smoke test)
SETUP.md        versions, connection, isolation rules, admin TODOs; ARM.md: arm operation
```

## Coding conventions

- Python >= 3.12, type hints everywhere, `from __future__ import annotations`.
- Small modules with one responsibility; scripts stay thin and call `eih`.
- All tunables in YAML under `configs/`, loaded with `eih.config.load_config`.
  No magic numbers in scripts.
- Every log record and output file carries a timestamp from the Jetson clock
  (`time.time_ns()` / ISO local time) next to the ZED image timestamp.
- SI units: metres, radians, seconds; nanosecond ints for timestamps.
- Check APIs against the current docs (ZED SDK 5.5 Python, i2rt, pupil-apriltags,
  rerun) and say when something is unverified rather than guessing.
