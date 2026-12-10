"""ICInspect lab server: runs on the Pi; a browser (over an SSH tunnel) controls the lights, preview, capture and data collection.

Start (on the Pi, preferably inside tmux):
    python3 acquire/lab_server.py --session S01 --shutter 33333
From the desktop:
    ssh -L 8001:localhost:8000 pi@raspberrypi.local     # then open http://localhost:8001

At the start of each session (lights mounted, chip in place):
    1. /api/awb          white balance with all LEDs on
    2. /api/calib_leds   per LED, the longest shutter that does not saturate; locked into session.json (shadow set)
    3. /api/calib_top    (from S04) chip on the stage; per LED and all-on, a long shutter that makes the body bright enough (top set)
    4. /api/plan?chips=1-80,281-300&orients=000,180&reps=1&shuffle=1&seed=20261204&sentinel=IC-400
Then keep pressing "capture next" (/api/capture_next?pin=no). Progress is read from the JSON files in the folder,
so a restarted server picks up where it left off; a set that fails the checks is moved to rejected/ and taken again.

From S04 every placement takes two sets (the top set only after /api/calib_top):
    shadow set  D, L1–L4, A       short shutter (paper not saturated): lead shadows, outline → bent leads
    top set     TD, TL1–TL4, TA    long shutter (max 250 ms, gain allowed): the body → scratches, contamination
    The paper always saturates in the top set: saturation is not checked, and linearity uses only pixels unsaturated in every frame.
    Switching back to a short shutter after one of about 500 ms or more once hung the camera (T04), so the cap is fixed at 250 ms.

API (all GET, JSON responses)
    /api/status                      current settings, free SD space
    /api/leds?mask=1010
    /api/controls?shutter=33333&gain=1.0
    /api/camera?on=0|1               close / open the camera (closing frees it for other programs)
    /api/awb
    /api/calib_leds[?target=0.8&max=200000]
    /api/calib_top[?target=0.2&max=250000&gain=1.0]   needs a chip on the stage (use the sentinel)
    /api/top?on=0|1                  pause / resume the top set (keeps the calibration)
    /api/plan?start=1&end=50&orients=000,180&reps=2[&sentinel=IC-001]
    /api/plan?chips=1-80,281-300&shuffle=1&seed=N[&orients=..&reps=..&sentinel=..]
                                     shuffle=1: defects (281–300) interleaved with good chips, one defect in every 5
    /api/progress
    /api/capture_next?pin=no|partial|yes
    /api/capture_sentinel
    /api/annotate?stem=IC-001_000_r1&pin=yes
    /api/capture?chip=IC-001&orient=000&rep=1   manual
/api/steps_load?file=plans/x.csv[&block=B_subtle]   load a step list (guided capture; the panel shows each step's instruction)
/api/capture_step[?pin=no]       capture the next step; /api/step_skip skips; /api/steps_off ends
    /api/snap?label=test             one shot with the current lights (scratch, not in the dataset)
    /api/session?name=S02
    /api/focus                       focus scores for five regions
Images
    /preview.jpg   /crop.jpg?cx=0.5&cy=0.5   /captures/<path>   /thumb/<path>
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np
from picamera2 import Picamera2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from leds import Leds  # noqa: E402
from chip_detect import crop_roi, detect_chip, rescale  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CAPS = ROOT / "captures"
SIZE = (2592, 1944)
FRAMES = [("D", "0000"), ("L1", "1000"), ("L2", "0100"),
          ("L3", "0010"), ("L4", "0001"), ("A", "1111")]
SINGLES = ["L1", "L2", "L3", "L4"]
# Top set (long exposure): names get a T prefix; same LED combinations as the shadow set
TOP_FRAMES = [("T" + n, m) for n, m in FRAMES]
TOP_SINGLES = ["T" + k for k in SINGLES]
TOP_CAP_US = 250000     # top-set shutter cap (T04: switching back after about 500 ms or more hangs the camera pipeline)
TOP_SAT = 0.95          # top-set linearity ignores pixels at 95% of full scale or more (the paper saturates anyway)
LIN_TOL = 0.12          # absolute linearity tolerance ±12% (S04 sentinel 1.079; changes are caught by the ±3% baseline check below); --lin-tol
LIN_REL_TOL = 0.03      # with a session baseline: within ±3% of it (placement alone is about ±1.5%; a loose contact is 5–15%)
DARK_MAX = 0.01         # dark / all-on < 1%
SAT_MAX = 0.1           # raw saturation < 0.1% (percent); since 2026-12-04 only near the chip (chip and lead shadows), not the paper in the corners
SAT_FRAME_WARN = 2.0    # whole-frame saturation above this % only warns
LIGHT_WARN = 0.10       # single-LED brightness (frame mean, same exposure) off the baseline by >10% → warn
LIGHT_FAIL = 0.20       # >20% → fail (LED or hood loose, bad contact); --light-fail
TOP_BODY_MIN = 0.05     # warn if the top-set body brightness (fraction of full scale) is below this: long shutter too short
# S04 groups (written into the JSON and the manifest only; analysis goes by chip ID)
DEFECT_RANGE = range(281, 301)                  # defects made in S03 (hundreds digit 2 = after the defect)
S02_ANOMALIES = {27, 35, 38, 59, 67}            # real anomalies confirmed in S02 (residue, ink)


def chip_group(chip):
    """chip ID → defect / anomaly_s02 / good / sentinel / other."""
    try:
        n = int(str(chip).split("-")[-1])
    except ValueError:
        return "other"
    if n in DEFECT_RANGE:
        return "defect"
    if n in S02_ANOMALIES:
        return "anomaly_s02"
    if 1 <= n <= 100:
        return "good"
    if n == 400:
        return "sentinel"
    return "other"


def parse_chips(spec):
    """'1-80,281-300,IC-400' → ['IC-001', …] (order kept, duplicates removed)."""
    out = []
    for part in str(spec).split(","):
        part = part.strip().upper().replace("IC-", "")
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            nums = range(a, b + 1) if a <= b else range(a, b - 1, -1)
        else:
            nums = [int(part)]
        for n in nums:
            c = f"IC-{n:03d}"
            if c not in out:
                out.append(c)
    return out


def strata(chip):
    """Stratum for interleaving: defects by type (281–285 bent up, 286–290 sideways, 291–295 scratch, 296–300 contamination), others by group."""
    g = chip_group(chip)
    if g == "defect":
        n = int(chip.split("-")[-1])
        return "defect_" + ["bent_up", "bent_side", "scratch", "contam"][(n - 281) // 5]
    return g


def assign_split(chips, k, seed):
    """Split chips evenly into k groups (e.g. a 0/180 group and a 90/270 group), dealing each stratum (defect type, good, S02 anomaly) in turn."""
    import random
    rng = random.Random(seed + 1)
    out, start = {}, 0
    layers = {}
    for c in chips:
        layers.setdefault(strata(c), []).append(c)
    for name in sorted(layers):
        cs = sorted(layers[name])
        rng.shuffle(cs)
        for i, c in enumerate(cs):
            out[c] = (start + i) % k
        start = (start + len(cs)) % k          # the next stratum starts at the group that is short → equal totals
    return out


def interleave(chips, seed):
    """Interleave defects with other chips: one defect at a random spot in every block of k, both lists shuffled.

    Purpose: keep defects from clustering in time, so "defect vs good" is not tied to capture time (lighting drift).
    """
    import random
    rng = random.Random(seed)
    defects = [c for c in chips if chip_group(c) == "defect"]
    others = [c for c in chips if chip_group(c) != "defect"]
    rng.shuffle(defects)
    rng.shuffle(others)
    if not defects:
        return others
    n_blocks = len(defects)
    out = []
    for i, d in enumerate(defects):
        # spread the other chips evenly over the blocks
        lo, hi = round(i * len(others) / n_blocks), round((i + 1) * len(others) / n_blocks)
        block = others[lo:hi]
        block.insert(rng.randint(0, len(block)), d)
        out += block
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


class Station:
    def __init__(self, args):
        self.lock = threading.Lock()
        self.leds = Leds(args.port)
        self.settle = args.settle
        self.shutter = args.shutter
        self.gain = args.gain
        self.max_single = args.max_single
        self.last = None
        self.buffers = args.buffers
        self.picam2 = None
        self.bits = 10
        self.set_session(args.session)
        self.camera_on()

    # ---------- camera on/off ----------
    def camera_on(self):
        if self.picam2 is not None:
            return
        self.picam2 = Picamera2()
        raw_fmt = self.picam2.sensor_format.replace("_CSI2P", "")
        self.bits = int("".join(ch for ch in raw_fmt if ch.isdigit()))
        cfg = self.picam2.create_video_configuration(
            main={"size": SIZE, "format": "RGB888"},
            lores={"size": (640, 480), "format": "YUV420"},
            raw={"size": SIZE, "format": raw_fmt},
            buffer_count=self.buffers,
        )
        self.picam2.configure(cfg)
        self.picam2.start()
        self.apply_controls()

    def camera_off(self):
        """Stop and release the camera (so other programs such as rpicam-still can use it)."""
        if self.picam2 is None:
            return
        try:
            self.picam2.stop()
        finally:
            self.picam2.close()
            self.picam2 = None

    def need_camera(self):
        if self.picam2 is None:
            raise RuntimeError("Camera is off: press Camera On or call /api/camera?on=1")

    # ---------- session and settings ----------
    def set_session(self, name):
        self.session = name
        self.outdir = CAPS / name
        self.outdir.mkdir(parents=True, exist_ok=True)
        p = self.outdir / "session.json"
        self.sess = json.loads(p.read_text()) if p.exists() else {}
        # detection parameters: tuned on real frames on 2026-11-30 (0.32 fits the body edge and excludes the leads); /api/detect_params changes them and saves to the session
        self.det_params = {"dark_ratio": 0.32, "open_frac": 0.05, **self.sess.get("det_params", {})}

    def save_session(self):
        (self.outdir / "session.json").write_text(json.dumps(self.sess, indent=2, ensure_ascii=False))

    def led_shutters(self):
        """Shutter per LED; all equal to shutter until calibrated."""
        ls = self.sess.get("led_shutters") or {}
        return {k: int(ls.get(k, self.shutter)) for k in SINGLES}

    def top_enabled(self):
        return bool(self.sess.get("top_shutters")) and self.sess.get("top_on", True)

    def top_shutters(self):
        """Top-set shutter per frame (TD uses TA's); {} until calibrated."""
        ts = self.sess.get("top_shutters") or {}
        if not ts:
            return {}
        out = {k: int(ts[k]) for k in TOP_SINGLES + ["TA"]}
        out["TD"] = out["TA"]
        return out

    def top_gain(self):
        return float(self.sess.get("top_gain", self.gain))

    def frame_us(self):
        # frame duration fixed to fit every shutter; only ExposureTime changes between shots
        top = list(self.top_shutters().values()) if self.top_enabled() else []
        return max(66667, max([self.shutter, *self.led_shutters().values(), *top]) + 2000)

    def apply_controls(self):
        if self.picam2 is None:   # camera off: remember the settings, apply on start
            return
        c = {"AeEnable": False, "ExposureTime": self.shutter, "AnalogueGain": self.gain,
             "FrameDurationLimits": (self.frame_us(), self.frame_us())}
        if "colour_gains" in self.sess:
            c.update(AwbEnable=False, ColourGains=tuple(self.sess["colour_gains"]))
        else:
            c.update(AwbEnable=True)   # not calibrated: let AWB run; call /api/awb before real data
        self.picam2.set_controls(c)
        time.sleep(0.5)

    def check_session_settings(self):
        """Shutter and gain must match the session's calibration, or brightness is not comparable."""
        s, g = self.sess.get("shutter_us"), self.sess.get("gain")
        if s is not None and (s != self.shutter or g != self.gain):
            raise RuntimeError(f"This session was calibrated at shutter {s} / gain {g}; current is "
                               f"{self.shutter} / {self.gain}. Change it back or start a new session.")

    def awb(self):
        self.need_camera()
        prev = self.leds.state
        self.leds.set("1111")
        self.picam2.set_controls({"AwbEnable": True})
        time.sleep(2.5)
        cg = self.picam2.capture_metadata()["ColourGains"]
        self.sess.update({"colour_gains": [round(cg[0], 4), round(cg[1], 4)],
                          "calibrated_at": datetime.now().isoformat(timespec="seconds"),
                          "shutter_us": self.shutter, "gain": self.gain})
        self.save_session()
        self.apply_controls()
        self.leds.set(prev)
        return self.sess

    # ---------- per-LED shutter calibration ----------
    def measure(self, exposure):
        """Take one raw frame; return (99.95th percentile − black level, saturated %, black level)."""
        req = self.grab(exposure)
        try:
            raw = self.raw_of(req)
            bl = req.get_metadata().get("SensorBlackLevels")
        finally:
            req.release()
        black = (bl[0] / 2 ** (16 - self.bits)) if bl else 0.0
        full = 2 ** self.bits - 1
        sub = raw[::2, ::2]
        p = float(np.percentile(sub, 99.95)) - black
        sat = float((sub >= 0.98 * full).mean() * 100)
        return p, sat, black

    def calib_leds(self, target=0.8, cap=None):
        """One LED at a time, set the shutter so the brightest 0.05% of pixels sit near target × full scale without saturating."""
        self.need_camera()
        if "colour_gains" not in self.sess:
            raise RuntimeError("Calibrate white balance first (/api/awb)")
        self.check_session_settings()
        cap = int(cap or self.max_single)
        lo = 2000
        full = 2 ** self.bits - 1
        prev = self.leds.state
        self.picam2.set_controls({"FrameDurationLimits": (cap + 2000, cap + 2000)})
        time.sleep(0.5)
        result = {}
        try:
            for name, mask in FRAMES[1:5]:
                self.leds.set(mask)
                t = self.shutter
                for _ in range(6):
                    p, sat, black = self.measure(t)
                    goal = target * (full - black)
                    t_new = t * goal / max(p, 1.0)
                    if sat > 0.01:                    # already saturated: p is clipped, back off more
                        t_new = min(t_new, t * 0.6)
                    t_new = int(round(np.clip(t_new, lo, cap) / 100) * 100)
                    if abs(t_new - t) / t < 0.05 and sat <= 0.01:
                        break
                    t = t_new
                p, sat, black = self.measure(t)
                result[name] = {"shutter_us": t, "p9995_frac": round(p / (full - black), 3),
                                "sat_pct": round(sat, 3), "hit_cap": t >= cap}
        finally:
            self.leds.set(prev)
        self.sess["led_shutters"] = {k: v["shutter_us"] for k, v in result.items()}
        self.sess["led_calib"] = {"at": datetime.now().isoformat(timespec="seconds"),
                                  "target": target, "cap_us": cap, "detail": result}
        self.save_session()
        self.apply_controls()
        return self.sess["led_calib"]

    # ---------- top set (long exposure) calibration ----------
    def body_mask_now(self):
        """All-on frame at the shadow-set shutter → find the chip → body mask (raw coordinates after 2×2 subsampling, shrunk 20%)."""
        prev = self.leds.state
        self.leds.set("1111")
        req = self.grab(self.shutter)
        try:
            bgr = req.make_array("main").copy()
        finally:
            req.release()
            self.leds.set(prev)
        det = detect_chip(bgr, **self.det_params)
        if not det:
            raise RuntimeError("No chip found: place a chip (sentinel) on the stage before top-set calibration")
        (cx, cy), ang = det["center_px"], det["angle_deg"]
        bl, bs = det["body_px"]
        pts = cv2.boxPoints(((cx / 2, cy / 2), (bl * 0.8 / 2, bs * 0.8 / 2), ang))
        m = np.zeros((SIZE[1] // 2, SIZE[0] // 2), np.uint8)
        cv2.fillPoly(m, [np.int32(np.round(pts))], 1)
        return m.astype(bool), det

    def measure_body(self, exposure, mask, gain=None):
        """Take one raw frame; return (body median − black level, black level)."""
        req = self.grab(exposure, gain=gain)
        try:
            raw = self.raw_of(req)
            bl = req.get_metadata().get("SensorBlackLevels")
        finally:
            req.release()
        black = (bl[0] / 2 ** (16 - self.bits)) if bl else 0.0
        sub = raw[::2, ::2][: mask.shape[0], : mask.shape[1]]
        return float(np.median(sub[mask])) - black, black

    def calib_top(self, target=0.2, cap=None, gain=None):
        """Top set: per LED and all-on, find the shutter that puts the body's raw median (shrunk 20%) at target × full scale.

        The shutter is capped at TOP_CAP_US; if that is still too dark the result is marked hit_cap and can be rerun with gain=2.
        The paper always saturates; ignored here.
        """
        self.need_camera()
        if "colour_gains" not in self.sess:
            raise RuntimeError("Calibrate white balance first (/api/awb)")
        self.check_session_settings()
        cap = int(min(int(cap or TOP_CAP_US), TOP_CAP_US))
        gain = float(gain or self.top_gain())
        full = 2 ** self.bits - 1
        mask, det = self.body_mask_now()
        prev = self.leds.state
        self.picam2.set_controls({"FrameDurationLimits": (cap + 2000, cap + 2000)})
        time.sleep(0.5)
        result = {}
        try:
            for name, mask_leds in TOP_FRAMES[1:]:
                self.leds.set(mask_leds)
                t = 50000
                for _ in range(6):
                    p, black = self.measure_body(t, mask, gain)
                    goal = target * (full - black)
                    t_new = int(round(np.clip(t * goal / max(p, 0.5), 2000, cap) / 100) * 100)
                    if abs(t_new - t) / t < 0.05:
                        break
                    t = t_new
                p, black = self.measure_body(t, mask, gain)
                result[name] = {"shutter_us": t, "body_frac": round(p / (full - black), 3),
                                "hit_cap": t >= cap}
        finally:
            self.leds.set(prev)
            self.picam2.set_controls({"AnalogueGain": self.gain})
        self.sess["top_shutters"] = {k: v["shutter_us"] for k, v in result.items()}
        self.sess["top_gain"] = gain
        self.sess["top_on"] = True
        self.sess["top_calib"] = {"at": datetime.now().isoformat(timespec="seconds"), "target": target,
                                  "cap_us": cap, "gain": gain, "detail": result,
                                  "chip_offset_mm": det.get("offset_mm")}
        self.save_session()
        self.apply_controls()
        return self.sess["top_calib"]

    # ---------- acquisition ----------
    def grab(self, exposure=None, gain=None):
        """Drop frames from before the LED switch; return only once the actual exposure (and gain) match the target."""
        self.need_camera()
        target = exposure or self.shutter
        ctrl = {"ExposureTime": target}
        if gain is not None:
            ctrl["AnalogueGain"] = gain
        self.picam2.set_controls(ctrl)
        for _ in range(self.settle):
            self.picam2.capture_request().release()
        exp = g = None
        for _ in range(20):
            req = self.picam2.capture_request()
            md = req.get_metadata()
            exp, g = md.get("ExposureTime"), md.get("AnalogueGain")
            ok_exp = exp and abs(exp - target) / target <= 0.01
            ok_gain = gain is None or (g and abs(g - gain) / gain <= 0.03)
            if ok_exp and ok_gain:
                return req
            req.release()
        raise RuntimeError(f"Exposure/gain not applied: wanted {target} µs / {gain}, got {exp} µs / {g}")

    def raw_of(self, req):
        return req.make_array("raw").view(np.uint16)[:, :SIZE[0]].astype(np.float32)

    def save(self, req, base, dng=True, target=None):
        target = target or self.shutter
        md = req.get_metadata()
        req.save("main", str(base) + ".jpg")
        if dng:
            req.save_dng(str(base) + ".dng")
        gray = req.make_array("main").mean(axis=2)
        exp = md.get("ExposureTime")
        rec = {"file": base.name, "ExposureTime": exp, "exposure_target_us": target,
               "AnalogueGain": md.get("AnalogueGain"), "ColourGains": md.get("ColourGains"),
               "SensorBlackLevels": md.get("SensorBlackLevels"),
               "SensorTemperature": md.get("SensorTemperature"),
               "jpg_mean": round(float(gray.mean()), 2),
               "jpg_sat_pct": round(float((gray >= 250).mean() * 100), 3)}
        if exp and abs(exp - target) / target > 0.01:
            rec["warning"] = f"Actual exposure {exp} ≠ set {target}"
        return rec

    def snap(self, label):
        d = CAPS / "scratch"
        d.mkdir(parents=True, exist_ok=True)
        base = d / f"{datetime.now():%Y%m%d_%H%M%S}_{label}"
        req = self.grab(self.shutter)
        try:
            rec = self.save(req, base, dng=False)
        finally:
            req.release()
        rec.update(leds=self.leds.state, path=f"scratch/{base.name}.jpg")
        return rec

    def retire_failed(self, stem):
        """If a set with this name failed its checks, move it to rejected/ so it can be retaken; refuse to overwrite one that passed."""
        meta_path = self.outdir / f"{stem}.json"
        if not meta_path.exists():
            return
        old = json.loads(meta_path.read_text())
        if old.get("checks", {}).get("pass") or old.get("checks", {}).get("accepted_by_user"):
            raise RuntimeError(f"{stem} already captured and passed (or accepted); not overwriting")
        rej = self.outdir / "rejected"
        rej.mkdir(exist_ok=True)
        tag = datetime.now().strftime("%H%M%S")
        for f in [meta_path, *self.outdir.glob(f"{stem}_*")]:
            if f.is_file():
                f.rename(rej / f"{f.stem}__{tag}{f.suffix}")

    def capture(self, chip, orient, rep=None, stem=None, kind="data", pin=None, extra=None):
        if "colour_gains" not in self.sess:
            raise RuntimeError("White balance not calibrated for this session: call /api/awb first")
        self.check_session_settings()
        stem = stem or f"{chip}_{orient}_r{rep}"
        self.retire_failed(stem)
        meta_path = self.outdir / f"{stem}.json"
        shut = self.led_shutters()
        top = self.top_shutters() if self.top_enabled() else {}
        tgain = self.top_gain()
        raws, records, exps = {}, [], {}
        traws, trecords, texps = {}, [], {}
        t0 = time.perf_counter()
        try:
            # shadow set (short shutter)
            for name, mask in FRAMES:
                target = shut[name] if name in SINGLES else self.shutter
                self.leds.set(mask)
                req = self.grab(target)
                try:
                    rec = self.save(req, self.outdir / f"{stem}_{name}", target=target)
                    raws[name] = self.raw_of(req)
                    if name == "A":
                        main_A = req.make_array("main").copy()
                finally:
                    req.release()
                exps[name] = rec["ExposureTime"] or target
                rec.update(frame=name, leds=mask, group="shadow")
                records.append(rec)
            # top set (long shutter, gain allowed)
            for name, mask in (TOP_FRAMES if top else []):
                target = top[name]
                self.leds.set(mask)
                req = self.grab(target, gain=tgain)
                try:
                    rec = self.save(req, self.outdir / f"{stem}_{name}", target=target)
                    traws[name] = self.raw_of(req)
                finally:
                    req.release()
                texps[name] = rec["ExposureTime"] or target
                rec.update(frame=name, leds=mask, group="top")
                trecords.append(rec)
        finally:
            self.leds.set("1111")      # back to all-on: the preview shows the next chip and detection keeps working
            if self.picam2 is not None:
                self.picam2.set_controls({"ExposureTime": self.shutter, "AnalogueGain": self.gain})
        elapsed = time.perf_counter() - t0
        checks = self.check_linearity(raws, exps, records)
        checks["elapsed_s"] = round(elapsed, 2)
        if top:
            tc = self.check_linearity(traws, texps, trecords, names=TOP_FRAMES, top=True)
            checks["top"] = tc
            if not tc["pass"]:
                checks["reasons"] += ["Top set: " + r for r in tc["reasons"]]
                checks["pass"] = False
        ref_lin = (self.sess.get("reference") or {}).get("linearity")
        if ref_lin:
            d = checks["sum_singles_over_all"] - ref_lin
            checks["linearity_vs_reference"] = round(d, 4)
            if abs(d) > LIN_REL_TOL:
                checks["reasons"].append(f"Linearity off reference by {d:+.3f} (ref {ref_lin:.3f}): LEDs, hood or wiring moved?")
                checks["pass"] = False
        pose = self.pose_from(main_A, self.outdir / f"{stem}_A_roi.jpg")
        warns = list(pose.get("warnings", [])) if pose.get("found") else ["Chip not found"]
        if pose.get("found"):
            try:
                pose.update(self.signatures(raws, exps, checks["black_level"], pose, main_A))
                pose["_linearity"] = checks["sum_singles_over_all"]
                pose["_single_means"] = checks["single_raw_means_scaled"]
                warns += self.compare_reference(pose, checks["pass"] and pose.get("ok"), stem)
                pose.pop("_linearity", None)
                pose.pop("_single_means", None)
            except Exception as e:
                warns.append(f"Signature computation failed: {e}")
            if top:
                try:
                    bf = self.body_fracs(traws, checks["top"]["black_level"], pose)
                    checks["top"]["body_frac"] = bf
                    dim = [k for k, v in bf.items() if k != "TD" and v < TOP_BODY_MIN]
                    if dim:
                        warns.append(f"Top set: body too dark ({', '.join(dim)} < {TOP_BODY_MIN:.0%}): rerun /api/calib_top or raise gain")
                except Exception as e:
                    warns.append(f"Top-set body brightness failed: {e}")
        # saturation: near the chip only (whole frame if no chip was found)
        near = self.sat_near_chip(raws, pose) if pose.get("found") else None
        checks["sat_near_chip_pct"] = near
        sat_src = near if near is not None else {"A": checks["A_raw_sat_pct"], **checks["L_raw_sat_pct"]}
        for k, v in sat_src.items():
            if v >= SAT_MAX:
                checks["reasons"].append(f"{k} saturated near chip {v}%" if near is not None else f"{k} saturated {v}%")
                checks["pass"] = False
        frame_sat = {"A": checks["A_raw_sat_pct"], **checks["L_raw_sat_pct"]}
        hot = [f"{k} {v}%" for k, v in frame_sat.items() if v >= SAT_FRAME_WARN]
        if hot:
            warns.append("High frame saturation (paper in corners?): " + ", ".join(hot))
        # single-LED brightness vs baseline (linearity only sees the four-LED sum, not one LED getting brighter or darker)
        ref_m = (self.sess.get("reference") or {}).get("single_means")
        if ref_m:
            dev = {k: round(checks["single_raw_means_scaled"][k] / ref_m[k] - 1, 3)
                   for k in SINGLES if ref_m.get(k)}
            checks["light_vs_reference"] = dev
            bad = {k: v for k, v in dev.items() if abs(v) > LIGHT_FAIL}
            mid = {k: v for k, v in dev.items() if LIGHT_WARN < abs(v) <= LIGHT_FAIL}
            if bad:
                checks["reasons"].append("Single LED far from reference: " + ", ".join(f"{k} {v:+.0%}" for k, v in bad.items())
                                         + " (LED or reflector loose / bad contact?)")
                checks["pass"] = False
            if mid:
                warns.append("Single LED differs from reference: " + ", ".join(f"{k} {v:+.0%}" for k, v in mid.items()))
        checks["pose_warnings"] = warns
        meta = {"stem": stem, "kind": kind, "chip": chip, "group": chip_group(chip),
                "block": self.sess.get("block"), "orientation": orient, "rep": rep,
                "session": self.session, "timestamp": datetime.now().isoformat(timespec="seconds"),
                "exposure_us": self.shutter, "led_shutters_us": shut, "gain": self.gain,
                "top_shutters_us": top or None, "top_gain": tgain if top else None,
                "colour_gains": self.sess["colour_gains"], "frames": records + trecords, "checks": checks,
                "placement": "free", "pin_in_hole": pin or None, "pose": pose,
                **(extra or {}),
                "led_port": self.leds.port, "git_commit": git_commit()}
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        self.write_manifest()
        meta["paths"] = [f"{self.session}/{stem}_{n}.jpg" for n, _ in FRAMES + (TOP_FRAMES if top else [])]
        if pose.get("found"):
            meta["paths"].append(f"{self.session}/{stem}_A_roi.jpg")
        return meta

    # ---------- chip detection ----------
    def pose_from(self, bgr, roi_path=None):
        """Full-resolution image → chip pose (JSON-safe dict); also saves a small upright ROI image."""
        try:
            det = detect_chip(bgr, **self.det_params)
        except Exception as e:                       # a detection failure must not fail the capture
            return {"found": False, "error": f"{type(e).__name__}: {e}"}
        if not det:
            return {"found": False}
        det.pop("_mask", None)
        if roi_path is not None:
            try:
                cv2.imwrite(str(roi_path), crop_roi(bgr, det), [cv2.IMWRITE_JPEG_QUALITY, 92])
            except Exception as e:
                det["roi_error"] = str(e)
        return det

    def signatures(self, raws, exps, black, det, bgr):
        """Computed for every set: focus score on the chip body, and each LED's relative brightness around the chip and on the body.

        "Light signature" = single LED (scaled to the all-on exposure) ÷ all-on, averaged in a ring around the chip.
        The LEDs are fixed to the stage, so the signature changes whenever the chip moves relative to them (placed elsewhere, base or LED bumped).
        """
        H, W = raws["A"].shape
        def poly_mask(pts):
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.int32(np.round(pts))], 1)
            return m.astype(bool)
        (cx, cy), ang = det["center_px"], det["angle_deg"]
        rl, rs = det["roi_size_px"]
        body = poly_mask(det["body_box_px"])
        roi = poly_mask(det["roi_box_px"])
        outer = poly_mask(cv2.boxPoints(((cx, cy), (rl * 1.7, rs * 1.7), ang)))
        ring = outer & ~roi

        def sig(mask):
            if mask.sum() < 100:
                return None
            mD, mA = float(raws["D"][mask].mean()), float(raws["A"][mask].mean())
            den = mA - mD
            out = []
            for k in SINGLES:
                s = exps["A"] / exps[k]
                out.append(round((s * (float(raws[k][mask].mean()) - black) - (mD - black)) / den, 4))
            return out

        # focus: central 70% of the upright body (away from edges and leads)
        g = cv2.cvtColor(crop_roi(bgr, det), cv2.COLOR_BGR2GRAY)
        hh, ww = g.shape
        bl, bs = det["body_px"]
        ih, iw = int(bl * 0.7), int(bs * 0.7)
        y0, x0 = (hh - ih) // 2, (ww - iw) // 2
        focus = float(cv2.Laplacian(g[y0:y0 + ih, x0:x0 + iw], cv2.CV_64F).var())
        return {"focus_body": round(focus, 2), "light_ring": sig(ring), "light_body": sig(body)}

    def body_fracs(self, raws, black, det):
        """Top set, per frame: body raw median (shrunk 20%) / full scale."""
        (cx, cy), ang = det["center_px"], det["angle_deg"]
        bl, bs = det["body_px"]
        pts = cv2.boxPoints(((cx / 2, cy / 2), (bl * 0.8 / 2, bs * 0.8 / 2), ang))
        any_raw = next(iter(raws.values()))
        h, w = any_raw.shape[0] // 2, any_raw.shape[1] // 2
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.int32(np.round(pts))], 1)
        m = m.astype(bool)
        full = 2 ** self.bits - 1
        return {k: round((float(np.median(r[::2, ::2][:h, :w][m])) - black) / (full - black), 4)
                for k, r in raws.items()}

    def sat_near_chip(self, raws, det):
        """Raw saturated fraction (%) near the chip (leads and shadows included, about 1.7× the ROI)."""
        try:
            H, W = raws["A"].shape
            (cx, cy), ang = det["center_px"], det["angle_deg"]
            rl, rs = det["roi_size_px"]
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.int32(np.round(cv2.boxPoints(((cx, cy), (rl * 1.7, rs * 1.7), ang))))], 1)
            m = m.astype(bool)
            full = 2 ** self.bits - 1
            return {k: round(float((raws[k][m] >= 0.98 * full).mean() * 100), 3) for k in ["A"] + SINGLES}
        except Exception:
            return None

    def compare_reference(self, pose, good, stem):
        """Compare with this session's baseline; without one, the first set that passes with a good placement becomes it."""
        ref = self.sess.get("reference")
        if not ref:
            if good:
                self.sess["reference"] = {"stem": stem, "focus_body": pose["focus_body"],
                                          "light_ring": pose["light_ring"], "light_body": pose["light_body"],
                                          "linearity": pose.get("_linearity"),
                                          "single_means": pose.get("_single_means"),
                                          "at": datetime.now().isoformat(timespec="seconds")}
                self.save_session()
            return []
        warns = []
        if ref.get("focus_body") and pose["focus_body"] < 0.7 * ref["focus_body"]:
            warns.append(f"Focus {1 - pose['focus_body'] / ref['focus_body']:.0%} below reference (chip tilted, lead in a hole, or camera bumped?)")
        r0, r1 = ref.get("light_ring"), pose.get("light_ring")
        if r0 and r1:
            dev = max(abs(a / b - 1) for a, b in zip(r1, r0) if b > 0.02)
            pose["light_ring_dev"] = round(dev, 3)
            if dev > 0.15:
                warns.append(f"Lighting around chip differs from reference by {dev:.0%} (chip off-centre, LEDs or base bumped?)")
        return warns

    def set_reference(self, stem=None):
        """Use the given (or latest) set as this session's baseline."""
        if stem is None:
            js = sorted((p for p in self.outdir.glob("*.json") if p.name != "session.json"),
                        key=lambda p: p.stat().st_mtime)
            if not js:
                raise RuntimeError("No capture available to use as reference yet")
            stem = js[-1].stem
        if "/" in stem or ".." in stem:
            raise ValueError("Invalid stem")
        m = json.loads((self.outdir / f"{stem}.json").read_text())
        p = m.get("pose") or {}
        if not p.get("found") or "focus_body" not in p:
            raise RuntimeError(f"{stem} has no chip detection; cannot be the reference")
        self.sess["reference"] = {"stem": stem, "focus_body": p["focus_body"],
                                  "light_ring": p.get("light_ring"), "light_body": p.get("light_body"),
                                  "linearity": (m.get("checks") or {}).get("sum_singles_over_all"),
                                  "single_means": (m.get("checks") or {}).get("single_raw_means_scaled"),
                                  "at": datetime.now().isoformat(timespec="seconds")}
        self.save_session()
        return self.sess["reference"]

    def detect_debug_jpg(self):
        """Debug image: preview + detected dark region (red) + box."""
        self.need_camera()
        yuv = self.picam2.capture_array("lores")
        y = np.ascontiguousarray(yuv[:480, :640])
        det = detect_chip(y, work_width=640, debug=True, **self.det_params)
        out = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)
        m = det.get("_mask") if det else None
        if m is not None:
            m = cv2.resize(m, (640, 480), interpolation=cv2.INTER_NEAREST) > 0
            out[m] = (0.5 * out[m] + np.array([0, 0, 127])).astype(np.uint8)
        if det and det.get("found"):
            from chip_detect import draw
            out = draw(out, det)
        txt = "found" if det and det.get("found") else "not found"
        cv2.putText(out, f"{txt} {self.det_params}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), det

    def detect_live(self):
        """Detect on the preview (lores 640×480 Y plane) and convert to full-resolution coordinates."""
        self.need_camera()
        yuv = self.picam2.capture_array("lores")
        y = np.ascontiguousarray(yuv[:480, :640])
        det = detect_chip(y, work_width=640, **self.det_params)
        if not det:
            return {"found": False}
        det = rescale(det, SIZE[0] / 640)
        det["center_norm"] = [det["center_px"][0] / SIZE[0], det["center_px"][1] / SIZE[1]]
        return det

    def check_linearity(self, raws, exps, records, names=FRAMES, top=False):
        """Linearity Σ(Li−D)/(A−D), light leak, saturation.

        top=True (top set): the paper saturates anyway → no saturation check; linearity uses only pixels below 95% of full scale in every frame.
        """
        bl = records[0]["SensorBlackLevels"]
        black = (bl[0] / 2 ** (16 - self.bits)) if bl else 0.0
        full = 2 ** self.bits - 1
        nD, nA = names[0][0], names[-1][0]
        singles = [n for n, _ in names[1:-1]]
        D, A = raws[nD], raws[nA]
        # scale each single LED to the all-on exposure: (Li − black) × (t_A / t_Li) − (D − black)
        scale = {k: exps[nA] / exps[k] for k in singles}
        Ln = {k: (raws[k] - black) * scale[k] - (D - black) for k in singles}
        L = sum(Ln.values())
        AD = A - D
        m = AD > 0.1 * np.percentile(AD, 99)
        if top:
            unsat = A < TOP_SAT * full
            for k in singles:
                unsat &= raws[k] < TOP_SAT * full
            m &= unsat
            if m.mean() < 0.01:
                return {"pass": False, "reasons": ["Not enough unsaturated pixels to check linearity (shutter too long?)"],
                        "black_level": black, "unsat_frac": round(float(m.mean()), 4)}
            Lm, ADm = L[m], AD[m]
        else:
            Lm, ADm = L, AD
        c = {
            "sum_singles_over_all": round(float(Lm.mean() / ADm.mean()), 4),
            "pixel_rel_rms": round(float(np.sqrt(np.mean((L - AD)[m] ** 2)) / AD[m].mean()), 4),
            "dark_over_all": round(float((D.mean() - black) / (A.mean() - black)), 5),
            "A_raw_sat_pct": round(float((A >= 0.98 * full).mean() * 100), 3),
            "L_raw_sat_pct": {k: round(float((raws[k] >= 0.98 * full).mean() * 100), 3) for k in singles},
            "single_raw_means_scaled": {k: round(float(Ln[k].mean()), 2) for k in singles},
            "single_scale_to_A": {k: round(v, 4) for k, v in scale.items()},
            "black_level": black, "raw_bits": self.bits,
        }
        if top:
            c["unsat_frac"] = round(float(m.mean()), 4)
        reasons = []
        if abs(c["sum_singles_over_all"] - 1) > LIN_TOL:
            reasons.append(f"Linearity {c['sum_singles_over_all']:.3f} outside ±{LIN_TOL:.0%}")
        if c["dark_over_all"] >= DARK_MAX:
            reasons.append(f"Dark frame too bright {c['dark_over_all']:.1%} (light leak?)")
        # shadow-set saturation is computed near the chip once it is found (sat_near_chip in capture())
        c["pass"] = not reasons
        c["reasons"] = reasons
        return c

    # ---------- collection flow ----------
    def set_plan(self, start, end, orients, reps, sentinel=None, chips=None, shuffle=False, seed=None,
                 every=20, split=None, order=None):
        chips = parse_chips(chips) if chips else [f"IC-{i:03d}" for i in range(start, end + 1)]
        if shuffle or split:
            seed = int(seed if seed is not None else datetime.now().strftime("%Y%m%d"))
        if shuffle:
            chips = interleave(chips, seed)
        chip_orients = None
        if split:
            # split = "000,180|090,270": chips in two groups, each shot in one pair of orientations (stratified evenly)
            sets = [[o.strip() for o in g.split(",") if o.strip()] for g in split.split("|")]
            # try several seeds and keep the one where the two groups are most even within every block, so groups are not tied to time or day
            best = None
            for off in range(500):
                a = assign_split(chips, len(sets), seed + off)
                bad = max(max(cnt) - min(cnt) for cnt in
                          ([sum(1 for c in chips[i:i + int(every)] if a[c] == g) for g in range(len(sets))]
                           for i in range(0, len(chips), int(every))))
                if best is None or bad < best[0]:
                    best = (bad, a)
                if bad <= 1:
                    break
            chip_orients = {c: sets[k] for c, k in best[1].items()}
        self.sess["plan"] = {"chips": chips, "orients": orients, "reps": reps,
                             "sentinel": sentinel or chips[0], "every": int(every),
                             "shuffle": bool(shuffle), "seed": seed, "split": split,
                             "chip_orients": chip_orients, "order": order,
                             "groups": {c: chip_group(c) for c in chips}}
        self.save_session()
        return self.progress()

    # ---------- step list (guided capture, e.g. the S06 subtle defects) ----------
    # CSV columns: chip, orient, rep, group, defect_type, level, physical_chip, instruction
    # rows with group = sentinel use the sentinel flow; others use capture(kind="step") and the whole row goes into the JSON.
    def load_steps(self, file, block=None):
        f = Path(file)
        if not f.is_absolute():
            f = ROOT / f
        if not f.exists():
            raise RuntimeError(f"Step file not found: {f}")
        with open(f, newline="", encoding="utf-8-sig") as fh:
            rows = [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(fh)]
        for r in rows:
            if not r.get("chip"):
                raise RuntimeError("Every step needs a chip")
            r["orient"] = r.get("orient") or "000"
            r["rep"] = int(r.get("rep") or 1)
        self.sess["steps"] = {"file": str(f), "rows": rows, "active": True,
                              "sentinel_stems": {}, "skipped": [],
                              "loaded_at": datetime.now().isoformat(timespec="seconds")}
        if block:
            self.set_block(block)
        self.save_session()
        return self.steps_progress()

    def steps_off(self):
        if self.sess.get("steps"):
            self.sess["steps"]["active"] = False
            self.save_session()
        return self.steps_progress()

    def step_stem(self, i, r):
        if r.get("group") == "sentinel":
            return (self.sess["steps"].get("sentinel_stems") or {}).get(str(i))
        return f"{r['chip']}_{r['orient']}_r{r['rep']}"

    def steps_progress(self):
        S = self.sess.get("steps")
        if not S or not S.get("active"):
            return {"active": False}
        rows, skipped = S["rows"], set(S.get("skipped") or [])
        done = []
        for i, r in enumerate(rows):
            st = self.step_stem(i, r)
            done.append(i in skipped or bool(st and self.item_ok(st)))
        nxt = next((i for i, d in enumerate(done) if not d), None)
        out = {"active": True, "file": Path(S["file"]).name, "total": len(rows),
               "done": sum(done), "skipped": sorted(skipped), "next": None}
        if nxt is not None:
            out["next"] = {**rows[nxt], "index": nxt + 1, "stem": self.step_stem(nxt, rows[nxt])}
            later = [i for i in range(nxt + 1, len(rows)) if not done[i]]
            if later:
                r2 = rows[later[0]]
                out["after"] = {"chip": r2["chip"], "group": r2.get("group"),
                                "defect_type": r2.get("defect_type"), "level": r2.get("level")}
        return out

    def capture_step(self, pin=None):
        sp = self.steps_progress()
        if not sp["active"]:
            raise RuntimeError("No step list loaded (/api/steps_load)")
        if sp["next"] is None:
            raise RuntimeError("Step list complete")
        i = sp["next"]["index"] - 1
        r = self.sess["steps"]["rows"][i]
        if r.get("group") == "sentinel":
            meta = self.capture_sentinel()
            self.sess["steps"]["sentinel_stems"][str(i)] = meta["stem"]
            self.save_session()
        else:
            extra = {"group": r.get("group") or chip_group(r["chip"]),
                     "step": {k: r.get(k) for k in ("defect_type", "level", "physical_chip", "instruction")}
                     | {"index": i + 1, "file": Path(self.sess["steps"]["file"]).name}}
            meta = self.capture(r["chip"], r["orient"], r["rep"], kind="step", pin=pin, extra=extra)
        meta["progress"] = self.progress()
        return meta

    def step_skip(self):
        sp = self.steps_progress()
        if not sp["active"] or sp["next"] is None:
            raise RuntimeError("Nothing to skip")
        self.sess["steps"].setdefault("skipped", []).append(sp["next"]["index"] - 1)
        self.save_session()
        return self.steps_progress()

    def set_block(self, name):
        """Record the current block (e.g. a new block after each deliberate refocus); written into every later JSON."""
        self.sess["block"] = name
        self.sess.setdefault("block_log", []).append(
            {"block": name, "at": datetime.now().isoformat(timespec="seconds")})
        self.save_session()
        return {"block": name}

    def item_ok(self, stem):
        p = self.outdir / f"{stem}.json"
        if not p.exists():
            return False
        try:
            c = json.loads(p.read_text()).get("checks", {})
            return bool(c.get("pass") or c.get("accepted_by_user"))
        except Exception:
            return False

    def accept(self, stem=None):
        """Keep a failed set after review (no retake). The reasons stay in the JSON for filtering later."""
        if stem is None:
            stem = (self.last or {}).get("stem")
        if not stem or "/" in stem or ".." in stem:
            raise ValueError("Nothing to accept")
        p = self.outdir / f"{stem}.json"
        m = json.loads(p.read_text())
        if m.get("checks", {}).get("pass"):
            return {"stem": stem, "note": "Already passed; no need to accept"}
        m["checks"]["accepted_by_user"] = True
        m["checks"]["accepted_at"] = datetime.now().isoformat(timespec="seconds")
        p.write_text(json.dumps(m, indent=2, ensure_ascii=False))
        self.write_manifest()
        return {"stem": stem, "accepted": True, "reasons": m["checks"].get("reasons")}

    def progress(self):
        plan = self.sess.get("plan")
        if not plan:
            return {"plan": None, "steps": self.steps_progress()}
        co = plan.get("chip_orients") or {}
        ors = lambda c: co.get(c, plan["orients"])          # per-chip orientations (S04 plan B)
        if plan.get("order") == "pass":
            # one orientation per pass: pass 1 = each group's first orientation (group A 000 → group B 090), pass 2 = the second (A 180 → B 270)
            sets = []
            for c in plan["chips"]:
                if ors(c) not in sets:
                    sets.append(ors(c))
            items = []
            for k in range(max(len(x) for x in sets)):
                for st in sets:
                    items += [(c, st[k], r) for c in plan["chips"] if ors(c) == st and k < len(st)
                              for r in range(1, plan["reps"] + 1)]
        else:
            items = [(c, o, r) for c in plan["chips"] for o in ors(c)
                     for r in range(1, plan["reps"] + 1)]
        done = [it for it in items if self.item_ok(f"{it[0]}_{it[1]}_r{it[2]}")]
        nxt = next((it for it in items if it not in done), None)
        chips_done = sum(all(self.item_ok(f"{c}_{o}_r{r}") for o in ors(c)
                             for r in range(1, plan["reps"] + 1)) for c in plan["chips"])
        n_sent = len([p for p in self.outdir.glob(f"{plan['sentinel']}_000_s*.json")
                      if self.item_ok(p.stem)])
        if plan.get("order") == "pass":
            # sentinel reminder by placements taken: once per every × orientations per chip
            per = int(plan["every"]) * max(len(ors(c)) for c in plan["chips"])
            due = n_sent < 1 + len(done) // per
        else:
            due = n_sent < 1 + chips_done // plan["every"]
        free = shutil.disk_usage(CAPS).free / 1e9
        per_set = 0.083 if self.top_enabled() else 0.042  # measured (S04): DNG 6.3 MB + JPG about 0.5 MB per frame; 6 frames about 41 MB, 12 about 83 MB
        fit = int(free / per_set)
        nxt_d = None
        if nxt is not None:
            nxt_d = {"chip": nxt[0], "orient": nxt[1], "rep": nxt[2], "group": chip_group(nxt[0]),
                     "stem": f"{nxt[0]}_{nxt[1]}_r{nxt[2]}", "index": plan["chips"].index(nxt[0]) + 1,
                     "item": items.index(nxt) + 1,
                     "n_chips": len(plan["chips"]),
                     "orient_k": ors(nxt[0]).index(nxt[1]) + 1, "n_orients": len(ors(nxt[0]))}
        return {"plan": plan, "total": len(items), "done": len(done), "chips_done": chips_done,
                "next": nxt_d, "sentinel_done": n_sent, "sentinel_due": due,
                "block": self.sess.get("block"),
                "disk_free_gb": round(free, 1), "sets_fit_on_disk": fit,
                "disk_low": fit < 20, "steps": self.steps_progress()}

    def capture_next(self, pin=None):
        pr = self.progress()
        if not pr.get("plan"):
            raise RuntimeError("No plan set yet (/api/plan)")
        if pr["next"] is None:
            raise RuntimeError("Plan complete")
        n = pr["next"]
        meta = self.capture(n["chip"], n["orient"], n["rep"], pin=pin)
        meta["progress"] = self.progress()
        return meta

    def capture_sentinel(self):
        plan = self.sess.get("plan")
        if not plan:
            raise RuntimeError("No plan set yet (/api/plan)")
        s = plan["sentinel"]
        k = 1
        while self.item_ok(f"{s}_000_s{k}"):
            k += 1
        meta = self.capture(s, "000", None, stem=f"{s}_000_s{k}", kind="sentinel")
        meta["progress"] = self.progress()
        return meta

    def annotate(self, stem, pin):
        if "/" in stem or ".." in stem:
            raise ValueError("Invalid stem")
        p = self.outdir / f"{stem}.json"
        meta = json.loads(p.read_text())
        meta["pin_in_hole"] = pin
        p.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        self.write_manifest()
        return {"stem": stem, "pin_in_hole": pin}

    def write_manifest(self):
        rows = []
        for p in sorted(self.outdir.glob("*.json")):
            if p.name == "session.json":
                continue
            try:
                m = json.loads(p.read_text())
            except Exception:
                continue
            c = m.get("checks", {})
            tc = c.get("top") or {}
            ts = m.get("top_shutters_us") or {}
            rows.append({
                "stem": m.get("stem", p.stem), "kind": m.get("kind", "data"),
                "chip": m.get("chip"), "group": m.get("group") or chip_group(m.get("chip")),
                "block": m.get("block"),
                "orientation": m.get("orientation"), "rep": m.get("rep"),
                "timestamp": m.get("timestamp"), "pass": c.get("pass"),
                "linearity": c.get("sum_singles_over_all"), "pixel_rel_rms": c.get("pixel_rel_rms"),
                "dark_over_all": c.get("dark_over_all"), "pin_in_hole": m.get("pin_in_hole"),
                "exposure_us": m.get("exposure_us"),
                **{f"{k}_us": (m.get("led_shutters_us") or {}).get(k) for k in SINGLES},
                "sensor_temp": (m.get("frames") or [{}])[0].get("SensorTemperature"),
                "chip_found": (m.get("pose") or {}).get("found"),
                "offset_x_mm": ((m.get("pose") or {}).get("offset_mm") or [None, None])[0],
                "offset_y_mm": ((m.get("pose") or {}).get("offset_mm") or [None, None])[1],
                "angle_deg": (m.get("pose") or {}).get("angle_deg"),
                "mm_per_px": (m.get("pose") or {}).get("mm_per_px"),
                "focus_body": (m.get("pose") or {}).get("focus_body"),
                "light_ring_dev": (m.get("pose") or {}).get("light_ring_dev"),
                "top_linearity": tc.get("sum_singles_over_all"),
                "top_gain": m.get("top_gain"),
                **{f"{k}_us": ts.get(k) for k in TOP_SINGLES + ["TA"]},
                **{f"{k}_body": (tc.get("body_frac") or {}).get(k) for k in TOP_SINGLES + ["TA"]},
                "pose_warnings": "; ".join(c.get("pose_warnings") or []),
            })
        if rows:
            fields = []
            for r in rows:                      # old and new formats in one session: union of columns
                fields += [k for k in r if k not in fields]
            with open(self.outdir / "manifest.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)

    # ---------- preview ----------
    def preview(self):
        self.need_camera()
        yuv = self.picam2.capture_array("lores")
        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV420p2BGR)
        return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def crop(self, cx, cy, w=800, h=600):
        self.need_camera()
        img = self.picam2.capture_array("main")
        x = int(np.clip(cx * SIZE[0] - w / 2, 0, SIZE[0] - w))
        y = int(np.clip(cy * SIZE[1] - h / 2, 0, SIZE[1] - h))
        roi = img[y:y + h, x:x + w]
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        focus = float(cv2.Laplacian(g, cv2.CV_64F).var())
        jpg = cv2.imencode(".jpg", roi, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        return jpg, focus

    def status(self):
        return {"session": self.session, "camera": self.picam2 is not None,
                "leds": self.leds.state, "shutter_us": self.shutter,
                "led_shutters_us": self.led_shutters(),
                "led_calibrated": "led_shutters" in self.sess,
                "gain": self.gain, "settle": self.settle,
                "awb_locked": "colour_gains" in self.sess,
                "colour_gains": self.sess.get("colour_gains"),
                "top_calibrated": bool(self.sess.get("top_shutters")),
                "top_on": self.top_enabled(),
                "top_shutters_us": self.top_shutters() or None,
                "top_gain": self.top_gain() if self.sess.get("top_shutters") else None,
                "block": self.sess.get("block"),
                "reference": self.sess.get("reference"),
                "disk_free_gb": round(shutil.disk_usage(CAPS).free / 1e9, 1)}


PAGE = """<!doctype html><meta charset=utf-8><title>ICInspect lab</title>
<style>body{font-family:sans-serif;margin:12px;background:#111;color:#ddd}
button{margin:2px;padding:6px 10px}img{border:1px solid #444}input{width:70px}
pre{background:#222;padding:8px;white-space:pre-wrap;max-height:260px;overflow:auto}
#thumbs img{width:200px;margin:2px}.box{border:1px solid #444;padding:8px;margin:8px 0}
#lamp{font-size:18px;padding:6px;margin:4px 0}.ok{background:#163;color:#cfc}.ng{background:#611;color:#fcc}
.warn{color:#fc6}
#views{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start}
#pvwrap{position:relative;width:640px;height:480px;cursor:crosshair}
#pvwrap img{position:absolute;left:0;top:0}
#box{position:absolute;border:2px solid #fd4;pointer-events:none}
#cross{position:absolute;left:319px;top:0;width:1px;height:480px;background:rgba(255,80,80,.5);pointer-events:none}
#cross2{position:absolute;left:0;top:239px;width:640px;height:1px;background:rgba(255,80,80,.5);pointer-events:none}
#crwrap{overflow:hidden;border:1px solid #444}
#cr{display:block;image-rendering:pixelated;border:0}
#fbar{height:10px;background:#333;margin-top:4px}#fbar div{height:10px;background:#6c6}
#fnum{font-size:22px;font-family:monospace}</style>
<h3>ICInspect lab <span id=st></span></h3>
<div id=nowb style="font-size:26px;line-height:1.5;padding:10px 14px;margin:0 0 10px;border:3px solid #555;border-radius:8px;background:#1b1b1b">(no plan set)</div>
<div id=views>
<div><div id=pvwrap onclick="pick(event)"><img id=pv width=640 height=480><canvas id=ov width=640 height=480 style="position:absolute;left:0;top:0;pointer-events:none"></canvas><div id=cross></div><div id=cross2></div><div id=box></div></div>
<div id=det style="font-size:16px;margin-top:4px">Detecting…</div>
<label><input type=checkbox id=follow checked style=width:auto> Zoom follows chip</label>
<small>&nbsp; Green = body, blue = body + leads, yellow = zoom area (uncheck to click the preview and pick)</small></div>
<div><div id=crwrap><img id=cr></div>
Zoom <select id=zm onchange="zoom()"><option value=1>1× (native pixels)<option value=2>2×</select>
<button onclick="setc(.5,.5)">Center</button>
Focus <span id=fnum>–</span> max <span id=fmax>–</span> <button onclick="fbest=0">Reset max</button>
<div id=fbar><div style="width:0"></div></div>
<small>Turn focus slowly: higher = sharper; when it starts to drop you just passed focus. Compare only at the same spot and lighting.</small></div>
</div>
<div class=box>
Camera: <button onclick="api('camera?on=1')">On</button><button onclick="api('camera?on=0')">Off</button>
<span id=camst></span> |
LEDs: <button onclick="api('leds?mask=0000')">All off</button>
<button onclick="api('leds?mask=1000')">L1</button><button onclick="api('leds?mask=0100')">L2</button>
<button onclick="api('leds?mask=0010')">L3</button><button onclick="api('leds?mask=0001')">L4</button>
<button onclick="api('leds?mask=1111')">All on</button><br>
Shutter <input id=sh value=33333> Gain <input id=gn value=1.0>
<button onclick="api('controls?shutter='+sh.value+'&gain='+gn.value)">Apply</button>
| Calibrate: <button onclick="api('awb')">① White balance</button>
<button onclick="api('calib_leds')">② LED shutters (shadow set)</button>
<button onclick="api('calib_top?gain='+tg.value)" title="Put a chip (sentinel) on the stage; finds a long shutter per LED + all-on so the body is bright enough">③ Top-set shutters</button>
Gain <input id=tg value=1.0 style=width:40px>
<button onclick="api('top?on=0')">Disable top set</button><button onclick="api('top?on=1')">Enable</button>
<button onclick="api('set_reference')" title="Use the latest set's focus and lighting as this session's reference">Reset reference (latest set)</button>
<span id=calst></span><br><span id=topst></span>
</div>
<div class=box>
<b>Collection</b>&nbsp; Plan: chips <input id=pc value="1-80,281-300" style=width:160px>
<label><input type=checkbox id=psh checked style=width:auto> Interleave defects</label>
<label title="Checked: one orientation per pass (finish all chips before rotating)"><input type=checkbox id=pord checked style=width:auto> One orientation per pass</label> seed <input id=psd value=20261204 style=width:80px>
Orientations <input id=po value="000,180" style=width:70px> Split <input id=psp value="000,180|090,270" style=width:120px title="Empty = every chip uses the orientations above; 000,180|090,270 = chips split into two groups, one shot at 0/180, the other at 90/270">
Reps <input id=pr value=1 style=width:40px>
Sentinel <input id=pst value=IC-400> every <input id=pev value=25 style=width:40px> chips
<button onclick="setplan()">④ Set plan</button><br>
Block <input id=blk value=B1 style=width:50px> <button onclick="api('block?name='+blk.value)" title="Start a new block after any deliberate change (e.g. refocus)">Set block</button>
<span id=blkst></span><br>
Step list <input id=sfile value="plans/subtle_S06.csv" style=width:190px> block <input id=sblk value=B_subtle style=width:70px>
<button onclick="api('steps_load?file='+encodeURIComponent(sfile.value)+'&block='+encodeURIComponent(sblk.value)).then(j=>prog_show(j.progress))">Load steps</button>
<button onclick="api('step_skip').then(j=>prog_show(j.progress))" title="Skip the current step (it stays in the list as skipped)">Skip step</button>
<button onclick="api('steps_off').then(j=>prog_show(j.progress))">Steps off</button><br>
<div id=prog>(no plan set)</div>
Lead in hole <select id=pin><option value="">not noted<option>no<option>partial<option>yes</select>
<button onclick="capnext()" style="font-size:18px;padding:8px 18px" id=capbtn>Capture next</button>
<button onclick="capsent()">Capture sentinel</button>
<button onclick="api('accept')" title="The last set failed but looks usable to you: keep it instead of retaking (reasons stay in the record)">Accept last set (no retake)</button>
<div id=lamp></div>
</div>
<details><summary>Manual capture</summary>
Chip <input id=chip value=test> Orientation <select id=ori><option>000<option>180</select>
Rep <input id=rep value=1 style=width:40px>
<button onclick="api('capture?chip='+chip.value+'&orient='+ori.value+'&rep='+rep.value).then(show)">Capture set</button>
<button onclick="api('snap?label=test')">Single shot</button></details>
<div id=thumbs></div><pre id=out></pre>
<script>
let camOn=true;
async function api(p){out.textContent='…';const r=await fetch('/api/'+p);const j=await r.json();
 out.textContent=JSON.stringify(j,null,1);upd(j);return j}
function upd(j){if(j.leds)st.textContent='LEDs '+j.leds;
 if('camera' in j){camOn=j.camera;camst.textContent=camOn?'● on':'○ off (released)';camst.style.color=camOn?'#6c6':'#c66'}
 if(j.led_shutters_us&&('awb_locked' in j))calst.innerHTML=(j.awb_locked?'WB ✓ ':'<span class=warn>WB not calibrated</span> ')+
  (j.led_calibrated?'LEDs ✓ ':'<span class=warn>LEDs not calibrated</span> ')+
  Object.entries(j.led_shutters_us).map(([k,v])=>k+' '+(v/1000).toFixed(1)+'ms').join('&nbsp; ')+
  (j.reference?'&nbsp; Reference ✓ '+j.reference.stem+' (focus '+j.reference.focus_body+')':'&nbsp; <span class=warn>Reference: first passing set will be used</span>');
 if('top_calibrated' in j)topst.innerHTML=j.top_calibrated?('Top set '+(j.top_on?'✓ enabled':'<span class=warn>disabled</span>')+'&nbsp; gain '+j.top_gain+'&nbsp; '+
  Object.entries(j.top_shutters_us).filter(([k])=>k!='TD').map(([k,v])=>k+' '+(v/1000).toFixed(0)+'ms').join('&nbsp; ')):'<span class=warn>Top set not calibrated (shadow set only, 6 frames)</span>';
 if('block' in j)blkst.textContent=j.block?('Current block '+j.block):'(no block set)';
 const ps=j.paths||(j.path?[j.path]:[]);if(ps.length)thumbs.innerHTML=ps.map(p=>'<a href="/captures/'+p+'" target=_blank><img src="/thumb/'+p+'?'+Date.now()+'"></a>').join('')}
function show(j){if(j.error){lamp.className='ng';lamp.textContent='Error: '+j.error;return}
 const c=j.checks;if(!c)return;const pw=(c.pose_warnings||[]).length;
 lamp.className=c.pass?(pw?'':'ok'):'ng';if(c.pass&&pw){lamp.style.background='#653';lamp.style.color='#ffd'}else{lamp.style.background='';lamp.style.color=''}
 lamp.textContent=(c.pass?'✓ PASS  ':'✗ FAIL (Capture next to retake, or Accept last set to keep): '+c.reasons.join('; ')+'  ')+j.stem+
  '  linearity '+c.sum_singles_over_all+'  dark '+(c.dark_over_all*100).toFixed(2)+'%  '+c.elapsed_s+' s'+
  ((c.pose_warnings||[]).length?'  ⚠ placement: '+c.pose_warnings.join('; '):'');
 if(j.progress)prog_show(j.progress)}
function prog_show(p){if(!p)return;const S=p.steps&&p.steps.active?p.steps:null;
 if(!S){stepsOn=false;capbtn.textContent='Capture next'}
 if(!p.plan){prog.textContent='(no plan set)';if(S)steps_show(S,p);return}
 nextOrient=p.next?p.next.orient:null;
 const gname={defect:'Defect',good:'Good',anomaly_s02:'S02 anomaly',sentinel:'Sentinel',other:'Other'};
 const n=p.next?('Next: <b style="font-size:20px">'+p.next.chip+' '+p.next.orient+'°</b> rep '+p.next.rep+' (set '+p.next.item+'/'+p.total+', '+(gname[p.next.group]||p.next.group)+')'):'<b>All done</b>';
 const NT={'000':'notch up ↑','090':'notch right →','180':'notch down ↓','270':'notch left ←'};
 const gcol={defect:'#f93',good:'#6c6',anomaly_s02:'#c9f',sentinel:'#6cf'};
 if(p.sentinel_due){nowb.style.borderColor='#f44';nowb.innerHTML='⚑ <b>Capture sentinel '+p.plan.sentinel+' first</b> (000°, notch up ↑) → press Capture sentinel'}
 else if(p.next){const x=p.next;nowb.style.borderColor=gcol[x.group]||'#555';
  nowb.innerHTML='Chip <b>'+x.index+'</b> / '+x.n_chips+'&nbsp; <b style="font-size:34px">'+x.chip+'</b>&nbsp; <span style="color:'+(gcol[x.group]||'#fff')+'">'+(gname[x.group]||x.group)+'</span><br>'+
  'Orientation <b style="font-size:34px">'+x.orient+'°</b>&nbsp; <b>'+(NT[x.orient]||'')+'</b>&nbsp; (orientation '+x.orient_k+' / '+x.n_orients+' for this chip)'+
  '<div style="font-size:16px;color:#aaa">Progress '+p.done+' / '+p.total+' sets ('+(100*p.done/p.total).toFixed(0)+'%)&nbsp; block '+(p.block||'—')+'&nbsp; SD room for ~'+p.sets_fit_on_disk+' sets'+(p.disk_low?'&nbsp; <span class=warn>⚑ SD almost full: sync and clean up</span>':'')+'</div>'}
 else{nowb.style.borderColor='#6c6';nowb.innerHTML='✓ All done'}
 if(S)steps_show(S,p);
 prog.innerHTML=n+'&nbsp; done '+p.done+'/'+p.total+' ('+(100*p.done/p.total).toFixed(1)+'%), chips '+p.chips_done+'/'+p.plan.chips.length+
  '&nbsp; sentinels '+p.sentinel_done+'&nbsp; SD free '+p.disk_free_gb+' GB (~'+p.sets_fit_on_disk+' sets)'+
  (p.disk_low?'&nbsp; <span class=warn>⚑ SD almost full: sync to desktop, then clean up</span>':'')+
  (p.sentinel_due?'&nbsp; <span class=warn>⚑ Sentinel due: '+p.plan.sentinel+'</span>':'')}
async function setplan(){const j=await api('plan?chips='+encodeURIComponent(pc.value)+'&shuffle='+(psh.checked?1:0)+'&seed='+psd.value+
 '&orients='+po.value+'&reps='+pr.value+'&sentinel='+pst.value+'&every='+pev.value+(psp.value?'&split='+encodeURIComponent(psp.value):'')+(pord.checked?'&order=pass':''));prog_show(j)}
let stepsOn=false;
async function capnext(){lamp.className='';lamp.textContent='Capturing…';const j=await api((stepsOn?'capture_step':'capture_next')+'?pin='+pin.value);show(j);pin.value=''}
const TNAME={good:'Good (held out)',sentinel:'Sentinel',tilt:'Body tilt',gloss_nailpolish:'Clear nail polish',gloss_marker:'Black marker',red_dot:'Red dot (control)',fine_scratch:'Fine scratch',bend_small:'Small lead bend'};
function steps_show(s,p){const x=s.next;stepsOn=true;capbtn.textContent='Capture step';
 if(!x){nowb.style.borderColor='#6c6';nowb.innerHTML='✓ Step list complete ('+s.done+' / '+s.total+')';nextOrient=null;return}
 nextOrient=x.orient;const t=x.group==='sentinel'?'sentinel':(x.group==='good'?'good':x.defect_type);
 const col=x.group==='sentinel'?'#6cf':(x.group==='good'?'#6c6':'#f93');nowb.style.borderColor=col;
 nowb.innerHTML='Step <b>'+x.index+'</b> / '+s.total+'&nbsp; <b style="font-size:34px">'+x.chip+'</b>&nbsp; <span style="color:'+col+'">'+(TNAME[t]||t||'')+
  (x.level?' · level '+x.level:'')+'</span>&nbsp; <b>'+x.orient+'° '+(NOTCH[x.orient]||'')+'</b>'+
  '<div style="font-size:24px;color:#fe8;margin:6px 0">'+(x.instruction||'')+'</div>'+
  '<div style="font-size:16px;color:#aaa">Done '+s.done+' / '+s.total+'&nbsp; block '+(p.block||'—')+'&nbsp; list '+s.file+
  (s.after?'&nbsp; then: '+s.after.chip+' '+(TNAME[s.after.group==='good'?'good':(s.after.group==='sentinel'?'sentinel':s.after.defect_type)]||'')+(s.after.level?' L'+s.after.level:''):'')+'</div>'}
async function capsent(){lamp.className='';lamp.textContent='Capturing sentinel…';const j=await api('capture_sentinel');show(j)}
// ---- focus view: click the preview to pick a spot, crop raw pixels, show the focus score ----
let cx=.5,cy=.5,fbest=0,crBusy=false;const CW=800,CH=600,SW=2592,SH=1944;
function setc(x,y){cx=Math.min(Math.max(x,CW/2/SW),1-CW/2/SW);cy=Math.min(Math.max(y,CH/2/SH),1-CH/2/SH);fbest=0;drawBox()}
function pick(e){follow.checked=false;const r=pvwrap.getBoundingClientRect();setc((e.clientX-r.left)/640,(e.clientY-r.top)/480)}
// ---- chip detection: draw the box, show the offset, let the zoom follow the chip ----
let detBusy=false;
function poly(ctx,pts,color,lw){const k=640/2592;ctx.strokeStyle=color;ctx.lineWidth=lw;ctx.beginPath();
 pts.forEach((p,i)=>i?ctx.lineTo(p[0]*k,p[1]*k):ctx.moveTo(p[0]*k,p[1]*k));ctx.closePath();ctx.stroke()}
// ---- placement guide: target box in the centre (body 9.81×6.35 mm, long side vertical) + 1 mm / 2 mm circles, coloured by placement quality ----
let gPxmm=92;            // full-resolution px/mm, updated when a chip is detected
let nextOrient=null;     // next set's orientation (from progress): the target box turns sideways for 090/270
const NOTCH={'000':'notch up','090':'notch right','180':'notch down','270':'notch left'};
function horiz(){return nextOrient==='090'||nextOrient==='270'}
const GOK=1.0,GWARN=2.0,AOK=3,AWARN=6;   // position mm, angle °
function drawGuide(ctx,col){const k=640/2592,s=gPxmm*k,cx=320,cy=240;
 ctx.save();ctx.strokeStyle=col;ctx.lineWidth=2;ctx.setLineDash([8,5]);
 if(horiz())ctx.strokeRect(cx-9.81*s/2,cy-6.35*s/2,9.81*s,6.35*s);else ctx.strokeRect(cx-6.35*s/2,cy-9.81*s/2,6.35*s,9.81*s);
 ctx.setLineDash([]);ctx.lineWidth=1.5;
 for(const r of [GOK,GWARN]){ctx.beginPath();ctx.arc(cx,cy,r*s,0,2*Math.PI);ctx.stroke()}
 ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(cx-12,cy);ctx.lineTo(cx+12,cy);ctx.moveTo(cx,cy-12);ctx.lineTo(cx,cy+12);ctx.stroke();ctx.restore()}
function guideText(ctx,txt,col){ctx.save();ctx.font='bold 18px sans-serif';const w=ctx.measureText(txt).width;
 ctx.fillStyle='rgba(0,0,0,.6)';ctx.fillRect(6,6,w+12,28);ctx.fillStyle=col;ctx.fillText(txt,12,27);ctx.restore()}
function mv(v,neg,pos){return Math.abs(v)<0.05?'':(v>0?neg:pos)+Math.abs(v).toFixed(1)+'mm'}
async function refreshDetect(){if(!camOn||detBusy)return;detBusy=true;
 try{const d=await fetch('/api/detect').then(r=>r.json());const ctx=ov.getContext('2d');ctx.clearRect(0,0,640,480);
  if(d.error){drawGuide(ctx,'#aaa');det.innerHTML='<span class=warn>Detection error: '+d.error+'</span>';return}
  if(!d.found){drawGuide(ctx,'#aaa');guideText(ctx,'Place chip in the dashed box'+(nextOrient?' ('+NOTCH[nextOrient]+')':''),'#fff');det.innerHTML='<span style="color:#f66">✗ No chip found</span> (LEDs on, whole chip in view)';return}
  gPxmm=1/d.mm_per_px;
  const o=d.offset_mm,r=Math.hypot(o[0],o[1]),rot=horiz()?d.angle_deg:90-Math.abs(d.angle_deg);
  const good=r<=GOK&&Math.abs(rot)<=AOK,soso=r<=GWARN&&Math.abs(rot)<=AWARN;
  const col=good?'#4f4':(soso?'#fc4':'#f55');
  drawGuide(ctx,col);
  poly(ctx,d.roi_box_px,'#4cf',1.5);poly(ctx,d.body_box_px,d.ok?'#4f4':'#fc4',2);
  // direction to move: push the chip opposite to the offset (screen directions)
  const hint=[mv(o[0],'← ','→ '),mv(o[1],'↑ ','↓ ')].filter(Boolean).join('  ');
  const nt=nextOrient&&NOTCH[nextOrient]?'  '+nextOrient+'° '+NOTCH[nextOrient]:'';
  guideText(ctx,(good?'✓ Position OK':((hint||'')+(Math.abs(rot)>AOK?'  rotate '+Math.abs(rot).toFixed(0)+'°':'')))+nt,col);
  det.innerHTML=(d.ok?'<span style="color:#6f6">✓ Chip</span>':'<span class=warn>⚠ '+d.warnings.join('; ')+'</span>')+
   '&nbsp; offset '+o[0].toFixed(1)+', '+o[1].toFixed(1)+' mm ('+r.toFixed(1)+' mm)&nbsp; tilt '+rot.toFixed(1)+'°&nbsp; scale '+(1/d.mm_per_px).toFixed(0)+' px/mm'+
   '&nbsp; <span style="color:'+col+'">'+(good?'Placement OK':(soso?'OK, closer to center is better':'Too far off'))+'</span>';
  if(follow.checked){const [nx,ny]=d.center_norm;if(Math.abs(nx-cx)>0.03||Math.abs(ny-cy)>0.03)setc(nx,ny);else{cx=Math.min(Math.max(nx,CW/2/SW),1-CW/2/SW);cy=Math.min(Math.max(ny,CH/2/SH),1-CH/2/SH);drawBox()}}}
 catch(e){}finally{detBusy=false}}
setInterval(refreshDetect,800);
function drawBox(){const w=640*CW/SW,h=480*CH/SH;box.style.left=(cx*640-w/2)+'px';box.style.top=(cy*480-h/2)+'px';box.style.width=w+'px';box.style.height=h+'px'}
function zoom(){const z=+zm.value;crwrap.style.width=CW+'px';crwrap.style.height=CH+'px';
 cr.style.width=(CW*z)+'px';cr.style.height=(CH*z)+'px';cr.style.marginLeft=(-(CW*z-CW)/2)+'px';cr.style.marginTop=(-(CH*z-CH)/2)+'px'}
async function refreshCrop(){if(!camOn||crBusy)return;crBusy=true;
 try{const r=await fetch('/crop.jpg?cx='+cx+'&cy='+cy+'&t='+Date.now());const f=parseFloat(r.headers.get('X-Focus'));
  const b=await r.blob();const u=URL.createObjectURL(b);const old=cr.src;cr.src=u;if(old.startsWith('blob:'))URL.revokeObjectURL(old);
  if(!isNaN(f)){fbest=Math.max(fbest,f);fnum.textContent=f.toFixed(1);fmax.textContent=fbest.toFixed(1);
   const pct=fbest?100*f/fbest:0;fbar.firstChild.style.width=pct+'%';fbar.firstChild.style.background=pct>95?'#6c6':pct>80?'#cc6':'#c66'}}
 catch(e){}finally{crBusy=false}}
drawBox();zoom();
setInterval(()=>{if(camOn)pv.src='/preview.jpg?'+Date.now()},700);
setInterval(refreshCrop,600);
api('status');fetch('/api/progress').then(r=>r.json()).then(prog_show);
setInterval(()=>fetch('/api/progress').then(r=>r.json()).then(prog_show).catch(()=>{}),8000);
</script>"""


def make_handler(st):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype, code=200, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def js(self, obj, code=200):
            self.send(json.dumps(obj, ensure_ascii=False, default=str).encode(),
                      "application/json; charset=utf-8", code)

        def file_path(self, rel):
            p = (CAPS / unquote(rel)).resolve()
            if CAPS.resolve() not in p.parents or not p.is_file():
                return None
            return p

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            path = u.path
            try:
                if path == "/":
                    return self.send(PAGE.encode(), "text/html; charset=utf-8")
                if path == "/preview.jpg":
                    with st.lock:
                        return self.send(st.preview(), "image/jpeg")
                if path == "/crop.jpg":
                    with st.lock:
                        jpg, f = st.crop(float(q.get("cx", 0.5)), float(q.get("cy", 0.5)))
                    return self.send(jpg, "image/jpeg", extra={"X-Focus": f"{f:.1f}"})
                if path == "/api/focus":
                    out = {}
                    with st.lock:
                        for k, (cx, cy) in {"center": (.5, .5), "tl": (.15, .15), "tr": (.85, .15),
                                            "bl": (.15, .85), "br": (.85, .85)}.items():
                            out[k] = round(st.crop(cx, cy)[1], 1)
                    return self.js(out)
                if path.startswith("/captures/") or path.startswith("/thumb/"):
                    rel = path.split("/", 2)[2]
                    p = self.file_path(rel)
                    if not p:
                        return self.js({"error": "not found"}, 404)
                    if path.startswith("/thumb/"):
                        img = cv2.imread(str(p))
                        img = cv2.resize(img, (img.shape[1] // 6, img.shape[0] // 6), interpolation=cv2.INTER_AREA)
                        return self.send(cv2.imencode(".jpg", img)[1].tobytes(), "image/jpeg")
                    ctype = {".jpg": "image/jpeg", ".json": "application/json; charset=utf-8",
                             ".csv": "text/csv; charset=utf-8"}.get(p.suffix, "application/octet-stream")
                    return self.send(p.read_bytes(), ctype)
                if path == "/api/status":
                    return self.js(st.status())
                if path == "/api/detect":
                    with st.lock:
                        return self.js(st.detect_live())
                if path == "/detect_debug.jpg":
                    with st.lock:
                        jpg, _ = st.detect_debug_jpg()
                    return self.send(jpg, "image/jpeg")
                if path == "/api/detect_params":
                    changed = False
                    for k in ("dark_ratio", "open_frac"):
                        if k in q:
                            st.det_params[k] = float(q[k])
                            changed = True
                    if changed:
                        st.sess["det_params"] = dict(st.det_params)
                        st.save_session()
                    return self.js(st.det_params)
                if path == "/api/progress":
                    return self.js(st.progress())
                with st.lock:
                    if path == "/api/leds":
                        st.leds.set(q["mask"])
                        return self.js(st.status())
                    if path == "/api/controls":
                        st.shutter = int(q.get("shutter", st.shutter))
                        st.gain = float(q.get("gain", st.gain))
                        if "settle" in q:
                            st.settle = int(q["settle"])
                        st.apply_controls()
                        return self.js(st.status())
                    if path == "/api/camera":
                        if q.get("on", "1") == "1":
                            st.camera_on()
                        else:
                            st.camera_off()
                        return self.js(st.status())
                    if path == "/api/awb":
                        st.awb()
                        return self.js(st.status())
                    if path == "/api/calib_leds":
                        res = st.calib_leds(float(q.get("target", 0.8)), q.get("max"))
                        return self.js({**st.status(), "led_calib": res})
                    if path == "/api/calib_top":
                        res = st.calib_top(float(q.get("target", 0.2)), q.get("max"), q.get("gain"))
                        return self.js({**st.status(), "top_calib": res})
                    if path == "/api/top":
                        st.sess["top_on"] = q.get("on", "1") == "1"
                        st.save_session()
                        st.apply_controls()
                        return self.js(st.status())
                    if path == "/api/block":
                        return self.js({**st.status(), **st.set_block(q["name"])})
                    if path == "/api/plan":
                        orients = [o.strip() for o in q.get("orients", "000,180").split(",") if o.strip()]
                        return self.js(st.set_plan(int(q.get("start", 1)), int(q.get("end", 50)),
                                                   orients, int(q.get("reps", 2)), q.get("sentinel"),
                                                   chips=q.get("chips"), shuffle=q.get("shuffle") == "1",
                                                   seed=q.get("seed"), every=int(q.get("every", 20)),
                                                   split=q.get("split"), order=q.get("order")))
                    if path == "/api/capture_next":
                        st.last = st.capture_next(q.get("pin") or None)
                        return self.js({**st.last, "leds": st.leds.state})
                    if path == "/api/capture_sentinel":
                        st.last = st.capture_sentinel()
                        return self.js({**st.last, "leds": st.leds.state})
                    if path == "/api/set_reference":
                        return self.js({**st.status(), "reference": st.set_reference(q.get("stem"))})
                    if path == "/api/steps_load":
                        return self.js({**st.load_steps(q["file"], q.get("block")), "progress": st.progress()})
                    if path == "/api/steps_off":
                        return self.js({**st.steps_off(), "progress": st.progress()})
                    if path == "/api/step_skip":
                        return self.js({**st.step_skip(), "progress": st.progress()})
                    if path == "/api/capture_step":
                        st.last = st.capture_step(q.get("pin") or None)
                        return self.js({**st.last, "leds": st.leds.state})
                    if path == "/api/accept":
                        return self.js({**st.accept(q.get("stem")), "progress": st.progress()})
                    if path == "/api/annotate":
                        return self.js(st.annotate(q["stem"], q.get("pin")))
                    if path == "/api/session":
                        st.set_session(q["name"])
                        st.apply_controls()
                        return self.js({**st.status(), "progress": st.progress()})
                    if path == "/api/snap":
                        st.last = st.snap(q.get("label", "snap"))
                        return self.js({**st.status(), **st.last})
                    if path == "/api/capture":
                        rep = q.get("rep", "1")
                        st.last = st.capture(q["chip"], q.get("orient", "000"), int(rep), kind="manual")
                        return self.js({**st.last, "leds": st.leds.state})
                return self.js({"error": "unknown path"}, 404)
            except Exception as e:
                return self.js({"error": f"{type(e).__name__}: {e}"}, 500)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=datetime.now().strftime("S%Y%m%d"))
    ap.add_argument("--shutter", type=int, default=33333, help="Shutter for dark / all-on frames, µs")
    ap.add_argument("--max-single", type=int, default=200000, help="Upper limit for single-LED shutter calibration, µs")
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--settle", type=int, default=4, help="Frames to drop after switching LEDs")
    ap.add_argument("--buffers", type=int, default=3)
    ap.add_argument("--port", help="Nano serial port (auto-detect by default)")
    ap.add_argument("--http", type=int, default=8000)
    ap.add_argument("--lin-tol", type=float, default=None, help="Absolute linearity tolerance (default 0.12)")
    ap.add_argument("--light-fail", type=float, default=None, help="Single-LED deviation from reference that fails a set (default 0.20)")
    args = ap.parse_args()
    if args.light_fail is not None:
        globals()["LIGHT_FAIL"] = args.light_fail
    if args.lin_tol is not None:
        global LIN_TOL
        LIN_TOL = args.lin_tol
    st = Station(args)
    srv = ThreadingHTTPServer(("127.0.0.1", args.http), make_handler(st))
    print(f"lab_server: session {st.session}, Nano {st.leds.port}, http://127.0.0.1:{args.http}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        st.leds.close()
        st.camera_off()


if __name__ == "__main__":
    main()
