"""One placement, 6 frames: D (all off), L1–L4 (single LEDs), A (all on); saves JPG + DNG + JSON
and checks linearity right away.

    python3 acquire/capture.py --chip IC-001                 # 0°, first placement
    python3 acquire/capture.py --chip IC-001 --orient 180 --rep 2
    python3 acquire/capture.py --chip test --session scratch  # test shot

The first run in a session does a 2-second auto white balance with all LEDs on and stores ColourGains in
captures/<session>/session.json; the rest of the session reuses them (so brightness stays comparable).
Stop station_server.py or any rpicam program first (only one program can hold the camera).
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from picamera2 import Picamera2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from leds import Leds  # noqa: E402

FRAMES = [("D", "0000"), ("L1", "1000"), ("L2", "0100"),
          ("L3", "0010"), ("L4", "0001"), ("A", "1111")]
SIZE = (2592, 1944)
ROOT = Path(__file__).resolve().parent.parent


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def raw_array(req, bits):
    a = req.make_array("raw").view(np.uint16)[:, :SIZE[0]]
    return a.astype(np.float32)


def grab(picam2, settle):
    """Drop frames already exposing or queued before the LED switch, then grab a fresh one."""
    for _ in range(settle):
        picam2.capture_request().release()
    return picam2.capture_request()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", required=True)
    ap.add_argument("--orient", default="000", choices=["000", "180"])
    ap.add_argument("--rep", type=int, default=1, help="placement number for this orientation")
    ap.add_argument("--session", default=datetime.now().strftime("S%Y%m%d"))
    ap.add_argument("--shutter", type=int, default=16667, help="µs")
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--settle", type=int, default=3, help="frames to drop after switching LEDs")
    ap.add_argument("--port")
    ap.add_argument("--no-dng", action="store_true")
    args = ap.parse_args()

    outdir = ROOT / "captures" / args.session
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.chip}_{args.orient}_r{args.rep}"
    meta_path = outdir / f"{stem}.json"
    if meta_path.exists():
        sys.exit(f"{meta_path}  exists; not overwriting. Use another --rep or delete it.")
    sess_path = outdir / "session.json"
    sess = json.loads(sess_path.read_text()) if sess_path.exists() else {}

    leds = Leds(args.port)
    picam2 = Picamera2()
    raw_fmt = picam2.sensor_format.replace("_CSI2P", "")       # unpacked to 16-bit for arithmetic
    bits = int("".join(ch for ch in raw_fmt if ch.isdigit()))
    frame_us = max(66667, args.shutter + 2000)
    cfg = picam2.create_still_configuration(
        main={"size": SIZE, "format": "RGB888"},
        raw={"size": SIZE, "format": raw_fmt},
        buffer_count=2,
    )
    picam2.configure(cfg)

    try:
        # ---- white balance: calibrated once per session with all LEDs on, then reused ----
        if "colour_gains" not in sess:
            leds.set("1111")
            picam2.set_controls({"AeEnable": False, "ExposureTime": args.shutter,
                                 "AnalogueGain": args.gain, "AwbEnable": True,
                                 "FrameDurationLimits": (frame_us, frame_us)})
            picam2.start()
            time.sleep(2.0)
            cg = picam2.capture_metadata()["ColourGains"]
            picam2.stop()
            sess = {"colour_gains": [round(cg[0], 4), round(cg[1], 4)],
                    "calibrated_at": datetime.now().isoformat(timespec="seconds"),
                    "shutter_us": args.shutter, "gain": args.gain}
            sess_path.write_text(json.dumps(sess, indent=2))
            print(f"White balance (all on): ColourGains = {sess['colour_gains']} → {sess_path}")
        if (sess.get("shutter_us"), sess.get("gain")) != (args.shutter, args.gain):
            print(f"⚠ this session was set up with shutter {sess.get('shutter_us')} / gain {sess.get('gain')}, "
                  f"now {args.shutter} / {args.gain}; brightness will not be comparable")

        picam2.set_controls({"AeEnable": False, "ExposureTime": args.shutter,
                             "AnalogueGain": args.gain, "AwbEnable": False,
                             "ColourGains": tuple(sess["colour_gains"]),
                             "FrameDurationLimits": (frame_us, frame_us)})
        picam2.start()
        time.sleep(1.0)   # let the settings take effect

        raws, records = {}, []
        t_start = time.perf_counter()
        for name, mask in FRAMES:
            leds.set(mask)
            req = grab(picam2, args.settle)
            try:
                md = req.get_metadata()
                base = outdir / f"{stem}_{name}"
                req.save("main", str(base) + ".jpg")
                if not args.no_dng:
                    req.save_dng(str(base) + ".dng")
                raws[name] = raw_array(req, bits)
                gray = req.make_array("main").mean(axis=2)
            finally:
                req.release()
            exp = md.get("ExposureTime")
            sat = float((gray >= 250).mean() * 100)
            records.append({"frame": name, "leds": mask, "file": base.name,
                            "ExposureTime": exp, "AnalogueGain": md.get("AnalogueGain"),
                            "ColourGains": md.get("ColourGains"),
                            "SensorBlackLevels": md.get("SensorBlackLevels"),
                            "jpg_mean": round(float(gray.mean()), 2), "jpg_sat_pct": round(sat, 3)})
            warn = ""
            if exp and abs(exp - args.shutter) / args.shutter > 0.01:
                warn = f"  ⚠ actual exposure {exp} µs ≠ set {args.shutter}"
            print(f"{name:2s} {mask}  JPG mean {gray.mean():6.1f}  clipped {sat:5.2f}%{warn}")
        leds.off()
        elapsed = time.perf_counter() - t_start

        # ---- linearity check (raw, black level removed) ----
        bl = records[0]["SensorBlackLevels"]
        black = (bl[0] / 2 ** (16 - bits)) if bl else 0.0
        full = 2 ** bits - 1
        D, A = raws["D"], raws["A"]
        L = sum(raws[f"L{i}"] - D for i in range(1, 5))
        AD = A - D
        mean_ratio = float(L.mean() / AD.mean())
        mask = AD > 0.1 * np.percentile(AD, 99)
        resid = float(np.sqrt(np.mean((L - AD)[mask] ** 2)) / AD[mask].mean())
        dark = float((D.mean() - black) / (A.mean() - black))
        a_sat = float((A >= 0.98 * full).mean() * 100)
        checks = {"sum_singles_over_all": round(mean_ratio, 4),
                  "pixel_rel_rms": round(resid, 4),
                  "dark_over_all": round(dark, 5),
                  "A_raw_sat_pct": round(a_sat, 3),
                  "black_level": black, "raw_bits": bits}
        print(f"\nLinearity: ΣLi−D / A−D = {mean_ratio:.3f} (target 1.00 ± 0.03)  "
              f"per-pixel relative error {resid * 100:.1f}%")
        print(f"dark / all-on = {dark * 100:.2f}% (target < 1%)   all-on raw saturated {a_sat:.2f}%")
        if abs(mean_ratio - 1) > 0.03:
            print("⚠ linearity failed: A saturated? stale frames after the LED switch (raise --settle)?")
        if dark > 0.01:
            print("⚠ dark frame too bright: light leak (box opening; tape over the Nano and Pi power LEDs)")
        if a_sat > 0.1:
            print("⚠ all-on saturated: lower --shutter")
        print(f"6 frames in {elapsed:.1f} s")

        meta_path.write_text(json.dumps({
            "chip": args.chip, "orientation": args.orient, "rep": args.rep,
            "session": args.session, "timestamp": datetime.now().isoformat(timespec="seconds"),
            "exposure_us": args.shutter, "gain": args.gain,
            "colour_gains": sess["colour_gains"], "frames": records, "checks": checks,
            "placement": "free", "pin_in_hole": None,
            "led_port": leds.port, "git_commit": git_commit(),
        }, indent=2))
        print(f"→ {outdir}/{stem}_*.jpg/.dng + {meta_path.name}")
    finally:
        picam2.stop()
        leds.close()


if __name__ == "__main__":
    main()
