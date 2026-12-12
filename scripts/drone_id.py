"""Print the number and radio settings of every Crazyflie connected via USB.

The drone number is the last byte of the radio address stored in the drone's EEPROM, e.g. 4 for
E7E7E7E704. Nothing is written to the drone, and the radio is not used.

The script talks to the drone directly instead of through cflib2, so it also works with firmware
that cflib2 does not support. It needs only the Python standard library, and Linux.

Usage:
    $ python3 scripts/drone_id.py
"""

from __future__ import annotations

import ctypes
import errno
import os
import struct
import sys
import time
from pathlib import Path

USB_ID = ("0483", "5740")  # vendor and product id of the Crazyflie 2.x
ADDRESS_PREFIX = "E7E7E7E7"  # of all drones in the lab, followed by the drone number
LAB_RADIO = (80, 2)  # channel and speed (2M) of the lab's drones, to check a damaged config
SPEEDS = {0: "250K", 1: "1M", 2: "2M"}

# Linux usbfs requests, see linux/usbdevice_fs.h
USB_CONTROL, USB_BULK = 0xC0185500, 0xC0185502
USB_CLAIM, USB_RELEASE = 0x8004550F, 0x80045510

MEM_PORT = 4  # CRTP port of the memory subsystem
MEM_INFO, MEM_READ = 0, 1  # its channels
MEM_TYPE_EEPROM = 0
CONFIG_MAGIC = b"0xBC"
CONFIG_SIZE = 21  # magic, version, channel, speed, pitch and roll trim, address, checksum

_libc = ctypes.CDLL(None, use_errno=True)


class UsbCrazyflie:
    """Minimal CRTP connection to a Crazyflie over USB, used as context manager."""

    def __init__(self, device: Path):
        """Open the USB device with the sysfs directory `device`."""
        bus, dev = (int((device / name).read_text()) for name in ("busnum", "devnum"))
        self._fd = os.open(f"/dev/bus/usb/{bus:03d}/{dev:03d}", os.O_RDWR)

    def __enter__(self) -> UsbCrazyflie:
        """Claim the drone and switch its communication to USB."""
        try:
            self._ioctl(USB_CLAIM, struct.pack("=I", 0))
            self._set_crtp_over_usb(True)
        except BaseException:
            os.close(self._fd)
            raise
        return self

    def __exit__(self, *_: object):
        """Switch the communication back and release the drone."""
        try:
            self._set_crtp_over_usb(False)
            self._ioctl(USB_RELEASE, struct.pack("=I", 0))
        except OSError:
            pass  # unplugged in the meantime
        finally:
            os.close(self._fd)

    def read_eeprom(self, length: int) -> bytes:
        """Read the first `length` bytes (at most 24) of the EEPROM."""
        n_memories = self._request(MEM_INFO, b"\x01", b"\x01")[1]
        for i in range(n_memories):
            info = self._request(MEM_INFO, bytes([2, i]), bytes([2, i]))
            if len(info) > 2 and info[2] == MEM_TYPE_EEPROM:
                start = struct.pack("<BI", i, 0)
                reply = self._request(MEM_READ, start + bytes([length]), start)
                if reply[5] != 0 or len(reply) < 6 + length:
                    raise OSError(errno.EIO, "The drone could not read its EEPROM")
                return reply[6 : 6 + length]
        raise OSError(errno.ENODEV, "The drone reports no EEPROM")

    def _request(self, channel: int, payload: bytes, reply_start: bytes) -> bytes:
        """Send a memory request and return the reply that starts with `reply_start`."""
        for _ in range(5):
            self._bulk(0x01, bytes([MEM_PORT << 4 | 3 << 2 | channel]) + payload, 1000)
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                try:
                    packet = self._bulk(0x81, None, 100)
                except TimeoutError:
                    continue
                # Other packets, e.g. of the console, arrive in between
                is_reply = packet and packet[0] >> 4 == MEM_PORT and packet[0] & 3 == channel
                if is_reply and packet[1:].startswith(reply_start):
                    return packet[1:]
        raise TimeoutError(errno.ETIMEDOUT, "The drone does not answer")

    def _set_crtp_over_usb(self, enable: bool):
        self._ioctl(USB_CONTROL, struct.pack("=BBHHHI4xQ", 0x40, 1, 1, enable, 0, 1000, 0))

    def _bulk(self, endpoint: int, data: bytes | None, timeout_ms: int) -> bytes:
        """Send `data`, or receive up to 64 bytes if it is None."""
        buffer = ctypes.create_string_buffer(data or b"", 64)
        size = 64 if data is None else len(data)
        address = ctypes.addressof(buffer)
        n = self._ioctl(USB_BULK, struct.pack("=III4xQ", endpoint, size, timeout_ms, address))
        return buffer.raw[:n]

    def _ioctl(self, request: int, arg: bytes) -> int:
        result = _libc.ioctl(self._fd, ctypes.c_ulong(request), ctypes.create_string_buffer(arg))
        if result < 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        return result


def describe_config(raw: bytes) -> str:
    """Describe the radio config block at the start of the EEPROM.

    If the start of the block is damaged, the address behind it is still used if the checksum fits
    it together with the lab's radio settings.
    """
    version, channel, speed = raw[4:7]
    high, low = struct.unpack("<BI", raw[15:20])
    address = f"{high:02X}{low:08X}"
    known = address.startswith(ADDRESS_PREFIX)
    name = f"cf{low & 0xFF}" if known else "unknown number"

    if raw[:4] == CONFIG_MAGIC and version == 0:
        return "unknown number: the drone has an old config without an address"
    if raw[:4] == CONFIG_MAGIC and sum(raw[:20]) % 256 == raw[20]:
        radio = f"channel {channel}, {SPEEDS.get(speed, f'speed {speed}')}"
        return f"{name}  (address {address}, {radio})"

    expected = CONFIG_MAGIC + struct.pack("<BBBff", 1, *LAB_RADIO, 0.0, 0.0) + raw[15:20]
    if known and sum(expected) % 256 == raw[20]:
        return (
            f"probably {name}  (address {address})\n"
            "  WARNING: the radio config is damaged, the number is recovered from what is left.\n"
            "  The drone may not be reachable at this address. Rewrite the config in cfclient."
        )
    return f"unknown number: the radio config is damaged ({raw.hex(' ')})"


def find_drones() -> list[Path]:
    """The sysfs directories of all connected Crazyflies."""
    ids = Path("/sys/bus/usb/devices").glob("*/idVendor")
    devices = sorted(f.parent for f in ids)
    return [
        d
        for d in devices
        if tuple((d / f).read_text().strip() for f in ("idVendor", "idProduct")) == USB_ID
    ]


def main() -> int:
    """Print the number of every connected drone, and return the exit code."""
    drones = find_drones()
    if not drones:
        print("No Crazyflie found via USB. Is it plugged in with a data cable, and switched on?")
        return 1
    failed = False
    for device in drones:
        serial = device / "serial"
        label = f"USB serial {serial.read_text().strip()}" if serial.exists() else device.name
        try:
            with UsbCrazyflie(device) as drone:
                result = describe_config(drone.read_eeprom(CONFIG_SIZE))
        except PermissionError:
            result = "no permission to access the drone, are the Crazyflie udev rules installed?"
            failed = True
        except OSError as e:
            busy = e.errno == errno.EBUSY
            result = "in use by another program, e.g. cfclient" if busy else f"failed: {e}"
            failed = True
        print(f"{label}: {result}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
