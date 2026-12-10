"""Loader for the ICInspect analysis package (numpy only).

    from ici_load import load_set, load_labels
    lab = load_labels("package/S06/labels.csv")          # list of dict
    s = load_set("package/S06/IC-281_000_r1.npz")
    s.img("L1")            # dark-subtracted, brightness per µs, float32 (linear)
    s.img("TL4")           # same for the top set (long exposure)
    s.rgb("TA")            # (3, H, W): R, G, B (black level removed; G is the mean of two)
    s.relight({"L1": .5, "L3": .5})   # any lighting mix from the single LEDs (linear sum)
    s.meta["group"], s.meta["orientation"], s.meta["px_per_mm_fullres"]
"""
import csv
import json
import numpy as np

SHADOW = ["L1", "L2", "L3", "L4"]
TOP = ["TL1", "TL2", "TL3", "TL4"]


class Set:
    def __init__(self, path):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        self.raw = {k: z[k] for k in z.files if k != "meta"}
        z.close()
        bl = self.meta.get("black_level_binned_gray") or 64
        self.black = float(bl)
        self.exp = self.meta["exposure_us"]
        self.gain = self.meta.get("analogue_gain") or {}

    def _dark_for(self, name):
        return "TD" if name.startswith("T") else "D"

    def img(self, name, subtract_dark=True, per_us=True):
        """Linear float32 image. subtract_dark: subtract the set's dark frame (D or TD), otherwise only the black level.
        per_us: divide by exposure (µs) and gain → images with different shutter / gain can be compared and added."""
        a = self.raw[name].astype(np.float32) - self.black
        if subtract_dark and name not in ("D", "TD"):
            d = self.raw[self._dark_for(name)].astype(np.float32) - self.black
            a = a - d * (self.exp[name] / self.exp[self._dark_for(name)])
        if per_us:
            a = a / (self.exp[name] * float(self.gain.get(name) or 1.0))
        return a

    def rgb(self, name="TA"):
        """(3, H, W) float32: R, G (mean of two), B, black level removed (no dark subtraction, not divided by exposure)."""
        r = self.raw[name + "_rgb"].astype(np.float32)
        bl1 = self.black / 4
        return np.stack([r[0] - bl1, r[1] / 2 - bl1, r[2] - bl1])

    def relight(self, weights, group="shadow"):
        """Relight from single LEDs: Σ w_i × L_i (per-µs linear images). group='top' uses TL1–TL4."""
        names = SHADOW if group == "shadow" else TOP
        key = lambda k: k if group == "shadow" else "T" + k.lstrip("T")
        return sum(w * self.img(key(k)) for k, w in weights.items() if key(k) in names)

    def linearity(self, group="shadow"):
        """Σ single LEDs / all-on (per µs); about 1.05 is normal (supply droop with all four on)."""
        names, a = (SHADOW, "A") if group == "shadow" else (TOP, "TA")
        s = sum(self.img(n) for n in names)
        A = self.img(a)
        m = A > 0.1 * np.percentile(A, 99)
        if group == "top":                                   # top set: the paper saturates, use unsaturated pixels only
            full = 4 * 1023 * 0.95
            m &= self.raw[a] < full
            for n in names:
                m &= self.raw[n] < full
        return float(s[m].mean() / A[m].mean())


def load_set(path):
    return Set(path)


def load_labels(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))
