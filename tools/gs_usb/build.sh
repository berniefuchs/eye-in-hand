#!/usr/bin/env bash
# Build the gs_usb kernel module for the running kernel. No sudo needed to build.
# The Jetson's NVIDIA kernel (6.8.12-1021-tegra) has no USB-CAN drivers, but ships
# complete headers, so the single-file upstream driver builds out of tree.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
KREL="$(uname -r)"                       # e.g. 6.8.12-1021-tegra
KBASE="${KREL%%-*}"                      # e.g. 6.8.12
KDIR="/lib/modules/$KREL/build"
URL="https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/drivers/net/can/usb/gs_usb.c?h=v$KBASE"

[ -f "$KDIR/Makefile" ] || { echo "kernel headers missing at $KDIR (package nvidia-l4t-kernel-headers)"; exit 1; }
if [ ! -f gs_usb.c ]; then
    echo "downloading gs_usb.c for kernel v$KBASE"
    curl -fL --progress-bar -o gs_usb.c "$URL"
fi
grep -q "SPDX-License-Identifier: GPL-2.0-only" gs_usb.c || { echo "gs_usb.c does not look like the kernel source"; exit 1; }
make KDIR="$KDIR"
echo
modinfo ./gs_usb.ko | grep -E "^(filename|vermagic|description|depends):"
cat <<MSG

Built gs_usb.ko for $KREL. To use it (needs sudo, run by a human):
  # one-off test (gone after reboot):
  sudo insmod $(pwd)/gs_usb.ko
  # permanent (autoloads when the adapter is plugged in):
  sudo install -D -m 644 $(pwd)/gs_usb.ko /lib/modules/$KREL/extra/gs_usb.ko && sudo depmod -a
Then unplug/replug the adapter and check:  ls /sys/class/net/  (expect a new canN)
Rebuild after any kernel package update (nvidia-l4t-kernel is on apt hold, so rarely).
MSG
