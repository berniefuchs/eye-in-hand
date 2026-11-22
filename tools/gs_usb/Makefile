# Out-of-tree build of the gs_usb CAN driver (CANable / candleLight USB-CAN adapters)
# for a kernel that ships without it (NVIDIA's 6.8.12-tegra on JetPack 7).
# Usage: ./build.sh   (downloads gs_usb.c for the running kernel, then runs this Makefile)
obj-m := gs_usb.o
KDIR ?= /lib/modules/$(shell uname -r)/build

all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
	rm -f gs_usb.c
