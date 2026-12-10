"""Pi side: control the 4 LEDs on the Nano over USB serial.

Run on its own = LED test (no camera):
    python3 acquire/leds.py            # finds the Nano, L1→L2→L3→L4→all on→all off
    python3 acquire/leds.py --port /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0
"""
import argparse
import glob
import sys
import time

import serial


def find_port():
    ports = sorted(glob.glob("/dev/serial/by-id/*"))
    if not ports:
        ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    if not ports:
        sys.exit("Nano not found: plug in USB and check ls /dev/serial/by-id/")
    if len(ports) > 1:
        print(f"several serial ports found, using the first: {ports[0]} (choose with --port)")
    return ports[0]


class Leds:
    def __init__(self, port=None, baud=115200):
        self.port = port or find_port()
        self.ser = serial.Serial(self.port, baud, timeout=2.0)
        # opening the port resets the Nano (DTR); wait for it to print READY
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            line = self.ser.readline().decode(errors="replace").strip()
            if line.startswith("READY ICINSPECT-LED"):
                break
        else:
            raise RuntimeError(f"{self.port} did not answer READY: firmware flashed? baud 115200?")
        self.state = "0000"

    def set(self, mask: str):
        """mask: four 0/1 characters for L1..L4, e.g. '1000'."""
        assert len(mask) == 4 and set(mask) <= {"0", "1"}, mask
        self.ser.reset_input_buffer()
        self.ser.write(f"L{mask}\n".encode())
        reply = self.ser.readline().decode(errors="replace").strip()
        if reply != f"OK {mask}":
            raise RuntimeError(f"unexpected reply from the Nano: {reply!r} (sent L{mask})")
        self.state = mask

    def off(self):
        self.set("0000")

    def close(self):
        try:
            self.off()
        finally:
            self.ser.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--dwell", type=float, default=1.0, help="seconds per state")
    args = ap.parse_args()
    with Leds(args.port) as leds:
        print(f"connected to {leds.port}")
        for name, mask in [("L1", "1000"), ("L2", "0100"), ("L3", "0010"),
                           ("L4", "0001"), ("all on", "1111"), ("all off", "0000")]:
            t0 = time.perf_counter()
            leds.set(mask)
            print(f"{name:4s} {mask}  reply {1000 * (time.perf_counter() - t0):.1f} ms")
            time.sleep(args.dwell)
