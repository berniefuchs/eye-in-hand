# Active Eye-in-Hand Target Localization

MIT 2.165 (Robotics) term project, Fall 2026 — Bernhard Fuchs.

A wrist-mounted camera on a 6-DoF arm (i2rt YAM) localizes a fiducial marker in 3D.
One image gives a precise bearing but weak depth, so the arm moves the camera
actively: a gaze controller keeps the marker centred in the image while the
redundant joints sweep the camera across the line of sight, creating the parallax
the estimator needs. Estimation uses a non-linearizing line-of-sight observer with
a global Lyapunov convergence guarantee (gradient and least-squares forms), with an
EKF as baseline. Validation in a MuJoCo simulation against exact ground truth and
on the real arm against probing with the gripper tip.

**The write-up is [`paper/paper.pdf`](paper/paper.pdf).** Its appendix maps the key
equations (estimation laws, Lyapunov arguments, excitation condition, control laws)
to the code in this repository.

## Repository layout

| Path | Contents |
|---|---|
| `eih/` | the library: camera (ZED), tag detection, estimators, gaze controller, arm supervisor/safety, simulation, session logs |
| `scripts/` | thin entry points: camera stream, supervisor, gaze controller, live estimator, calibration, probing, simulation experiments, evaluation, video rendering |
| `configs/` | all tunables (YAML): camera and tags, supervisor limits, experiment conditions, joint trajectories |
| `tests/` | pytest suite: safety filter, estimators (Lyapunov decay), gaze, kinematics, trajectories |
| `paper/` | LaTeX source, figure scripts, built PDF |
| `tools/` | USB–CAN driver build, udev rules |
| `data/` | logs and recordings (gitignored) |
| `setup.sh`, `SETUP.md`, `ARM.md` | Jetson setup, versions and isolation rules, arm operation manual |

## Running without hardware

The simulation stack needs only a Python 3.12 venv plus [i2rt](https://github.com/i2rt-robotics/i2rt)
(for the YAM MuJoCo model) and `mujoco`:

```bash
git clone https://github.com/i2rt-robotics/i2rt.git ~/i2rt
uv venv && uv pip install -e ~/i2rt -e . mujoco pytest
.venv/bin/python -m pytest tests          # 52 tests, no hardware
.venv/bin/python scripts/sim_experiment.py             # the paper's simulation study
.venv/bin/python scripts/render_video.py               # renders the demo video (mp4)
```

## Running on hardware

The bench setup (Jetson Orin Nano, ZED X Nano on a 3D-printed wrist mount, i2rt YAM
over CAN) is installed by `setup.sh`; exact versions and constraints are in
`SETUP.md`, arm operation in `ARM.md`.

**Safety.** The arm moves only through `scripts/arm_supervisor.py` (single owner of
the CAN bus, mode locking, joint/velocity/workspace safety filter, motor timeout)
with an operator at the bench who can cut power. Every script that can move the arm
says so in its `--help` and requires an explicit confirmation flag. Camera and
estimator code never imports the arm interface.
