# Questions for the team lead

## ZED SDK / ZED Link driver upgrade on the club Jetson (2026-11-19)

**Question:** May I upgrade the shared Jetson from ZED SDK 5.5 + ZED Link Duo
driver 1.4.4 to **ZED SDK 5.6 + driver 1.5.0** (both released 2026-11-16)?

**Why:** opening a ZED X camera on the current versions sometimes triggers a
camera restart that also restarts NVIDIA's Argus daemon, wedges the camera
coprocessor (RTCPU), and once crashed the whole board (2026-11-19). Stereolabs'
release notes for 5.6 and 1.5.0 name exactly these bugs as fixed (details in
`SETUP.md`, section "GMSL2 capture instability").

**Impact:** system-level change on a shared machine. Needs sudo, unholding the
driver package, and a reboot; about 30 minutes of downtime. ROS 2 Jazzy plans
are unaffected. The driver stays the `L4T39.2.0` build Stereolabs ships for
JetPack 7.2.x.

**Update 2026-11-22:** a third incident on a clean boot, with nothing else running:
the second camera open of the session panicked the camera coprocessor firmware
(RCE watchdog) and the Argus daemon restarted. Each incident costs a reboot of
the shared board. The scripts now refuse to open a camera after a fault.
**Update 2026-11-22, later:** a fourth incident with the same pattern. On the current
versions the board gives exactly one successful camera open per boot; every
further open needs a reboot first. This blocks normal iteration on the camera side.

**If no:** we keep working with one camera open at a time and accept occasional
restarts, but the risk of another board crash remains.

## After the upgrade (2026-11-30)

Driver 1.5.1 + SDK 5.6.0 are installed; the crashes are gone (thanks). One issue
remains: a cleanly closed ZED X Nano cannot be reopened until the Jetson reboots
(SDK: "no NEW_FRAME state within 20000ms budget"; `ZED_Explorer --check`: "0 images
received", recommends reboot; daemon restart does not help). We work around it with
one camera session per boot. **Question:** may I open a Stereolabs support ticket
from the club's account with the logs in SETUP.md, or should you?
