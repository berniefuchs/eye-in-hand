# CAN setup for the i2rt YAM on the Jetson

The Orin's on-board CAN controller (mttcan) owns `can0`. The arm's CANable 2
adapter (candlelight firmware, driver `gs_usb` built in `tools/gs_usb/`) comes
up as `can1`. `configs/default.yaml` uses `arm.can_channel: can1`.

## Bring the interface up (needs root, after every boot or replug)

```bash
sudo ip link set can1 up type can bitrate 1000000
ip -details link show can1        # expect "state ERROR-ACTIVE" and bitrate 1000000
```

## Optional: let `bernie` do that without a password

`sudoers-can` installs as `/etc/sudoers.d/can` (mode 0440) and allows only
`ip link set can1 ...`:

```bash
sudo install -m 0440 tools/can/sudoers-can /etc/sudoers.d/can && sudo visudo -c
```

## Optional: persistent name keyed on the adapter's USB serial

`90-can-yam.rules` renames the adapter to `can_yam` regardless of enumeration
order. Fill in the serial from `udevadm info -a -p /sys/class/net/can1 | grep serial`,
then:

```bash
sudo install -m 0644 tools/can/90-can-yam.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules
```

and set `arm.can_channel: can_yam` in the config. Not installed yet.
