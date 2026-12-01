# Jetson setup for the eye-in-hand project

Everything project-specific lives in `/home/bernie/eye-in-hand` (this repo) and
`/home/bernie/i2rt` on the Jetson. No sudo is needed or used.

## Jetson software (installed by the club admin, do not change)

| Component | Version |
|---|---|
| Board | Jetson Orin Nano 8GB Developer Kit (shared, HURC) |
| JetPack | 7.2.1 = Jetson Linux (L4T) 39.2.1, Ubuntu 24.04 |
| CUDA | 13.2.2 |
| System Python | 3.12 (never modified; we use an isolated venv) |
| ZED Link Duo driver | 1.4.4 (L4T 39.2.0 build) |
| ZED SDK | 5.5.x, Python API installer at `/usr/local/zed/get_python_api.py` |
| Cameras | ZED X Nano, serial 97064762, on the arm wrist (ours); club ZED X, serial 41766967, on the other GMSL2 port |
| Arm | i2rt YAM 6-DoF + gripper, USB-CAN adapter, `can0` at 1 Mbit/s |
| ROS | ROS 2 Jazzy planned by the club; this project does not use ROS |

`nvidia-l4t-*` and `stereolabs-*` packages are on apt hold.
**Never run or suggest `apt upgrade`** on this machine; it would break the
L4T / ZED driver pairing for everyone.

## Connecting

| SSH host | Network | Notes |
|---|---|---|
| `jetson-hotspot` | phone hotspot | primary; `ForwardAgent yes` so no GitHub key is stored on the Jetson |
| `jetson-usb` | USB device network, `192.168.55.1` | backup, unreliable |

eduroam does not work: it blocks device-to-device connections, so the laptop
cannot reach the Jetson on it.

Typical session: VS Code Remote-SSH to `jetson-hotspot`, then work in `tmux`
so long-running scripts survive a dropped hotspot connection.

Rerun web viewer (see `scripts/camera_tag_test.py --rerun`) needs two ports
forwarded, the HTTP viewer and the gRPC data server:

```bash
ssh -L 9090:localhost:9090 -L 9876:localhost:9876 jetson-hotspot
```

Then open the URL the script prints (it includes the gRPC address as a query
parameter).

## Isolation rules

- Everything of ours is in `~/eye-in-hand` and `~/i2rt`.
- Python runs from `~/eye-in-hand/.venv` (uv, Python 3.12, **no**
  `--system-site-packages`). pyzed is installed into that venv from the SDK
  installer script. Nothing is `pip install`ed into system Python.
- We do not touch `/opt/ros`, `/usr/local/zed`, system Python, or the club's
  home directories and repos.
- The arm moves only when someone is at the bench who can cut its power.
  The scripts in this first batch never command the arm.

## Setting up (first time, and after a reflash)

```bash
# on the Jetson
git clone git@github.com:berniefuchs/eye-in-hand.git ~/eye-in-hand   # agent forwarding
cd ~/eye-in-hand
./setup.sh
source .venv/bin/activate
python scripts/camera_tag_test.py       # lists cameras; put the Nano serial in configs/default.yaml
```

`setup.sh` is idempotent: re-run it any time. It

1. installs `uv` into `~/.local/bin` if missing;
2. creates `.venv` with `uv venv --python 3.12 --seed`;
3. checks for `gcc`, `cmake` and `Python.h` and stops with an "ask the admin"
   message if they are missing (several dependencies compile from source on
   aarch64: ruckig for i2rt, pupil-apriltags, lgpio);
4. clones i2rt to `~/i2rt` if missing and installs it and this repo editable
   (`uv pip install -e ~/i2rt -e .`);
5. installs pyzed. Preferred route: run a copy of
   `/usr/local/zed/get_python_api.py` with the venv's Python from a scratch
   directory (the installer pip-installs the downloaded wheel into the
   interpreter that runs it). On the HURC Jetson that script is not present,
   so the fallback reads the SDK version from `/usr/local/zed/include` and
   downloads the wheel the installer would have fetched:
   `https://download.stereolabs.com/zedsdk/5.5/whl/linux_aarch64/pyzed-5.5-cp312-cp312-linux_aarch64.whl`
   (a thin Cython wrapper that loads `libsl_zed.so` from `/usr/local/zed/lib`).
   Override with `ZED_SDK_VERSION=5.5 ./setup.sh` if version detection fails;
6. re-applies the pins (i2rt pins `numpy==2.2.6`);
7. runs a smoke test importing pyzed.sl, i2rt, mujoco, numpy, cv2,
   pupil_apriltags and printing their versions.

After a reflash, the admin first reinstalls JetPack, the ZED Link Duo driver,
the ZED SDK and the items in the table below; then the steps above rebuild
everything of ours from the repo. Data under `data/` is not in git: copy it to
the laptop regularly with

```bash
rsync -avz jetson-hotspot:eye-in-hand/data/ ~/eye-in-hand-data/
```

## Admin TODO (system-wide, needs sudo)

| Item | Why | Status |
|---|---|---|
| `tmux` | keep sessions alive over the hotspot | DONE 2026-11-19 |
| `can-utils` (`candump`, `cansend`) | debug the arm's CAN bus | DONE 2026-11-19 |
| `build-essential`, `cmake`, `python3-dev` | compile ruckig, pupil-apriltags, lgpio from source (no aarch64 wheels) | present (checked by setup.sh) |
| sudoers rule for `bernie`: `/etc/sudoers.d/can` from `tools/can/sudoers-can` (only `ip link set can_yam *`) | bring the arm's CAN interface up without full sudo | reinstall needed after the rename to `can_yam` |
| udev rule `tools/can/90-can-yam.rules` (names the CANable `can_yam`) | persistent interface name | active since the 2026-11-22 reboot; config uses `can_yam` |
| `gs_usb.ko` built from `tools/gs_usb/` and installed to `/lib/modules/$(uname -r)/extra/` | NVIDIA's 6.8.12-tegra kernel ships no USB-CAN driver | DONE 2026-11-22; rebuild after a kernel update |
| `sudo usermod -aG zed bernie` | `/usr/local/zed` is `drwxrwx--- rover:zed`, so only the `zed` group can load `libsl_zed.so`. | DONE 2026-11-19 |
| `sudo usermod -aG imu bernie` (DONE 2026-11-19) | the ZED Link driver's udev rule (`/etc/udev/rules.d/99-imu.rules`: `SUBSYSTEM=="bmi_spsc", GROUP="imu", MODE="0660"`) makes the camera IMU nodes `/dev/spsc_bmi0/1` `root:imu`. Without the group, `Camera.open()` logs `Cannot open device /dev/spsc_bmi0: Permission denied` and fails with `CAMERA MOTION SENSORS NOT DETECTED`, even with `sensors_required=False`. Log out and back in afterwards. | TODO |
| `git` | present on JetPack by default; verify | TODO |

Update the status column once the admin has done each item.

## Known risks

- i2rt's `pyproject.toml` (main, Nov 2026) pins `numpy==2.2.6` and requires
  `ruckig>=0.19.4`, `rerun-sdk>=0.32.2`, `mujoco>=3.3.5`, `python-can==4.5.0`
  and more. On aarch64 it also pulls `rpi-lgpio` (Raspberry Pi GPIO) through a
  platform marker; it should compile but is never imported here.
- pupil-apriltags 1.0.4.post11 ships no aarch64 wheel and builds from source.
- The ZED X Nano's supported resolutions were not confirmed from the docs.
  `configs/default.yaml` asks for HD1200 at 30 fps; the test script prints the
  resolution and fps the SDK actually opened.

## GMSL2 capture instability (found 2026-11-19)

Observed chain on this board (ZED Link Duo driver 1.4.4, ZED SDK 5.5, L4T 39.2.1):

1. `Camera.open()` sometimes sees a capture error ("stream reported capture
   failure", "Corrupted frames were detected").
2. The SDK then restarts the GMSL camera; that restart stops and starts
   `nvargus-daemon` (visible in `journalctl -u nvargus-daemon`).
3. The kernel's camera coprocessor can then wedge: `release channel IVC failed,
   reboot RTCPU to recover`, `RTCPU is in a bad state`, Argus `isp capture
   setup ioctl failed: 5`. Once (16:52) `nvargus-daemon` segfaulted and the
   whole board crashed a few minutes later.

Stereolabs' release notes for **ZED SDK 5.6** (2026-11-16) name both symptoms:
"Fixed GMSL cameras restarting after a single correctable capture error with
JetPack 7.1 and newer, which usually also restarted the Argus daemon" and
"Fixed the Argus daemon sometimes crashing when the SDK restarted a GMSL camera".
**ZED Link driver 1.5.0** (2026-11-16, build `L4T39.2.0`, the tag Stereolabs
uses for JetPack 7.2 and 7.2.1) adds "Integrated NVIDIA kernel patches to resolve
potential kernel crashes" and "Fixed an intermittent camera detection failure on
ZED Link Duo and Quad". Upgrading both is the fix; it is a system-level change on
the shared Jetson (driver .deb is on apt hold; SDK is a `.run` installer).

Second incident the same day (17:27, no daemon restart involved): during
`open()` the camera coprocessor firmware itself panicked
(`[RCE] ... WatchdogCallbackTaskOutOfBounds "cap-ctrl-ivc-0"`, `RCE WATCHDOG
FAILURE: HALTING`, `Camera RTCPU gone bad! restoring it immediately`). The
kernel had logged no RTCPU/IVC fault at all during the two successful opens
after the clean boot; faults began with the first wedge at 17:10 and the RTCPU
never fully recovered (`ivc channel driver missing` after every restore).
Third incident 2026-11-22 18:11: the *second* camera open of a clean boot (the first,
ten minutes earlier, was fine) panicked the RCE watchdog again and restarted
`nvargus-daemon`; no kill, no crash, nothing else running. So the fault is not
only triggered by interrupted opens. The camera scripts now check the kernel log
and refuse to open after a fault (`eih.camera.capture_preflight`).
Fourth incident 2026-11-22 18:21, same pattern: first open after boot fine (300
frames), second open panics the RCE watchdog. **On SDK 5.5 / driver 1.4.4 this board
reliably gives one camera open per boot.** Consequence: run `camera_stream.py`
once per bench session and leave it running (it is the camera's single owner,
like the supervisor for the arm); use `--max-frames` only when a reboot is
acceptable afterwards.
**Rule: after any RTCPU/IVC fault in `journalctl -k`, reboot the Jetson before
opening a camera again.** Check with:
`journalctl -k -b --no-pager | grep -ciE "IVC .*failed|RTCPU|RCE WATCHDOG"` (0 = clean).

Until then: one `open()` at a time, never kill a process while it is opening,
check `ps -o etimes -C nvargus-daemon` is older than a minute before opening,
and if an open fails wait for the daemon rather than retrying. A clean boot
opened both cameras on the first try. Crash reports land in `/var/crash`
(root-only); enabling a persistent journal (`sudo mkdir -p /var/log/journal`)
keeps kernel logs across a crash.

Sensor modes reported by Argus for the ZED X Nano: 1920x1200 @ 60, 960x600 @ 120,
1920x1080 @ 60 (so HD1200 @ 60 fps is available if needed).

## Arm (i2rt YAM) on the CAN bus, verified 2026-11-22

- Adapter: CANable 2 (candlelight / gs_usb, USB id 1d50:606f, serial
  005F0033594E501820313332). The Orin's on-board controller is `can0`; the
  adapter is `can_yam` (udev rule; `can1` without it). Bring-up: `sudo ip link set can_yam up type can bitrate 1000000`.
- All seven DaMiao motors answered register reads over `can1`: joint motors
  ESC_ID 1..6, gripper ESC_ID 7, replies on MST_ID = ID + 16 (i2rt's `p16` mode).
- `TIMEOUT` register = 8000 on every motor, which is the value i2rt's own
  `set_timeout.py --timeout` writes (its README calls this the 400 ms failsafe).
  Never run `set_timeout.py` without `--timeout`; that disables the failsafe.
- Contact levels, least to most invasive: register reads (no enable) ->
  `ping_motors.py` (enables and disables each motor, zero gains) -> the robot
  object (`get_yam_robot`, starts a control loop that holds the pose). The last
  two count as operating the arm: person at the bench, power cut in reach.
- `ping_motors.py --channel can1` (2026-11-22, person at the bench): all seven
  motors online, status "normal", MOSFET 24-26 C, rotor 23-24 C, bus errors 0.
  Parked pose read during the ping (motor angles, rad): m1 -1.636, m2 -0.001,
  m3 +0.001, m4 -0.086, m5 +0.036, m6 +0.072, gripper m7 -2.563.
- Power supply: 24 V brick; i2rt's docs say "flip the supply switch". Use a
  switched power strip as the cut if the brick has no switch.

## Laptop (WSL) simulation venv

The arm supervisor runs against i2rt's MuJoCo model on the laptop (WSLg shows
the viewer window). One-time setup in WSL:

```bash
git clone https://github.com/i2rt-robotics/i2rt.git ~/i2rt && git -C ~/i2rt checkout 234d895   # same commit as the Jetson
cd ~/projects/eye-in-hand && uv venv --python 3.12 --seed .venv && uv pip install -e ~/i2rt -e . pytest
.venv/bin/python scripts/arm_supervisor.py --sim --viewer
```

pyzed is not available here; camera scripts still run only on the Jetson.

## After the upgrade to driver 1.5.1 + SDK 5.6.0 (2026-11-30)

- The coprocessor panics are gone: six camera opens on one boot, zero RTCPU/IVC
  fault lines, no crash, no reboot forced by the board.
- What remains: the **first** open per boot works; every later open fails after
  20 s with the SDK's "no NEW_FRAME state within 20000ms budget / Corrupted frames
  were detected", after which the SDK restarts `nvargus-daemon`. `sudo systemctl
  restart zed_x_daemon`, `sl.Camera.reboot(serial)` (returns INVALID FUNCTION CALL
  for GMSL) and waiting do not recover it; `ZED_Explorer --check` reports
  "Stream: FAILED (opened, but only 0 image(s) received in 3 s)" and recommends a
  reboot. Only a reboot recovers the stream.
- Operating mode: **one camera session per boot**, started once with
  `camera_stream.py` and left running; everything else consumes its detections.
  The camera scripts record the session in `data/.camera_session_boot_<id>` and
  refuse a second open with a clear message (`--force-open` overrides).
- Worth a Stereolabs support ticket (ZED X Nano fw 2001, Duo 1.5.1, SDK 5.6.0,
  JetPack 7.2.1): a GMSL camera that is closed cleanly cannot be reopened.
- `tools/can/sudoers-can` now also allows `systemctl restart zed_x_daemon` and
  `nvargus-daemon` for bernie (installed 2026-11-30).
