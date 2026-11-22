# CAN setup for the i2rt YAM on the Jetson

The Orin's on-board CAN controller (mttcan) owns `can0`. The arm's CANable 2
adapter (candlelight firmware, driver `gs_usb` built in `tools/gs_usb/`) comes
up as `can1`, or as `can_yam` once the udev rule below is installed (it is, since
2026-11-22). `configs/default.yaml` uses `arm.can_channel: can_yam`.

## Bring the interface up (needs root, after every boot or replug)

```bash
sudo ip link set can_yam up type can bitrate 1000000
ip -details link show can_yam        # expect "state ERROR-ACTIVE" and bitrate 1000000
```

## Optional: let `bernie` do that without a password

`sudoers-can` installs as `/etc/sudoers.d/can` (mode 0440) and allows only
`ip link set can_yam ...`:

```bash
sudo install -m 0440 tools/can/sudoers-can /etc/sudoers.d/can && sudo visudo -c
```

## Optional: persistent name keyed on the adapter's USB serial

`90-can-yam.rules` renames the adapter to `can_yam` regardless of enumeration
order. The serial (005F0033594E501820313332) is already filled in. Then:

```bash
sudo install -m 0644 tools/can/90-can-yam.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules
```

and set `arm.can_channel: can_yam` in the config. Installed and active since 2026-11-22.
