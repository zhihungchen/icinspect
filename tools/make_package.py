#!/usr/bin/env python3
"""Turn raw captures (DNG + JSON) into a small analysis package for the cloud / Colab.

Usage (desktop):
  python3 tools/make_package.py ~/icinspect_data/captures/S06 ~/icinspect_data/package
  → ~/icinspect_data/package/S06/<stem>.npz, labels.csv, README.txt

One compressed .npz per set (one placement):
  D, L1, L2, L3, L4, A, TD, TL1, TL2, TL3, TL4, TA   gray, 2×2 binned (R+G+G+B summed, uint16, linear, black level not removed)
  A_rgb, TA_rgb                                     3×H×W: R, G1+G2, B (also linear, black level kept; for chalk colour)
  meta                                              JSON string: capture settings, crop position, black level, class, orientation, pose…
- Crop: centred on the chip centre stored in the JSON, CROP×CROP at full resolution (default 1664, about 17 mm, leads and shadows included), shifted inward at the frame edge.
- Linearity: A ≈ Σ(Li−D)×(t_A/t_Li)+D still holds (up to one factor per set), so relighting and dark subtraction work on the package.
- Only sets that passed the checks; nothing from rejected/.
- Extra blocks (kind = "step", e.g. B_subtle in S06): group comes from the JSON, defect_type from step.defect_type in the JSON;
  where what was done differs from the plan, plans/subtle_<session>_corrections.csv overrides it (stem, defect_type, detail).
Needs numpy only (no rawpy / tifffile).
"""
import csv, json, struct, sys
from pathlib import Path
import numpy as np

CROP = 1664          # full-resolution crop side (px), a multiple of 4
FRAMES = ["D", "L1", "L2", "L3", "L4", "A", "TD", "TL1", "TL2", "TL3", "TL4", "TA"]
RGB = ["A", "TA"]
W, H = 2592, 1944
DEFECT_TYPE = {**{n: "bent_up" for n in range(281, 286)}, **{n: "bent_side" for n in range(286, 291)},
               **{n: "scratch" for n in range(291, 296)}, **{n: "contam" for n in range(296, 301)}}
S02_ANOMALIES = {27, 35, 38, 59, 67}


def read_dng(path):
    """picamera2 DNG: 10-bit, MSB first, tightly packed, GBRG. Returns (H, W) uint16 and the black level."""
    b = Path(path).read_bytes()
    bo = "<" if b[:2] == b"II" else ">"
    off = struct.unpack(bo + "I", b[4:8])[0]
    n = struct.unpack(bo + "H", b[off:off + 2])[0]
    tags = {}
    for i in range(n):
        t, ty, c, v = struct.unpack(bo + "HHII", b[off + 2 + 12 * i: off + 14 + 12 * i])
        tags[t] = (ty, c, v)
    w, h = tags[256][2], tags[257][2]
    bits = tags[258][2]
    start, count = tags[273][2], tags[279][2]           # always read StripOffsets
    assert bits == 10 and count == w * h * 10 // 8, f"unexpected format: {bits} bit, {count} bytes"
    raw = np.frombuffer(b, np.uint8, count, start).reshape(-1, 5).astype(np.uint16)
    px = np.empty((raw.shape[0], 4), np.uint16)
    px[:, 0] = (raw[:, 0] << 2) | (raw[:, 1] >> 6)
    px[:, 1] = ((raw[:, 1] & 0x3F) << 4) | (raw[:, 2] >> 4)
    px[:, 2] = ((raw[:, 2] & 0x0F) << 6) | (raw[:, 3] >> 2)
    px[:, 3] = ((raw[:, 3] & 0x03) << 8) | raw[:, 4]
    black = None
    if 50714 in tags:                                   # BlackLevel (4 SHORTs)
        ty, c, v = tags[50714]
        black = list(struct.unpack(bo + "%dH" % c, b[v: v + 2 * c])) if c * 2 > 4 else [v & 0xFFFF]
    return px.reshape(h, w), black


def crop_origin(cx, cy):
    x0 = int(round(cx - CROP / 2)) // 2 * 2         # even offset keeps the Bayer phase (GBRG)
    y0 = int(round(cy - CROP / 2)) // 2 * 2
    return min(max(x0, 0), W - CROP), min(max(y0, 0), H - CROP)


def bin_gray(raw, x0, y0):
    a = raw[y0:y0 + CROP, x0:x0 + CROP].astype(np.uint32)
    return (a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]).astype(np.uint16)


def bin_rgb(raw, x0, y0):
    a = raw[y0:y0 + CROP, x0:x0 + CROP]
    g1, b_, r, g2 = a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2]   # GBRG
    return np.stack([r, (g1.astype(np.uint32) + g2).astype(np.uint16), b_])


def group_of(chip, meta_group, kind=None):
    n = int(chip.split("-")[-1])
    if kind == "step" and meta_group:                 # extra block: group set in the step list
        return meta_group
    if meta_group in ("bent_found",):
        return meta_group
    if n in DEFECT_TYPE:
        return "defect"
    if n in S02_ANOMALIES:
        return "anomaly_s02"
    if n == 400:
        return "sentinel"
    return "good"


def physical(n):
    """Physical chip: last two digits (IC-547 → 47); the sentinel IC-400 is its own (400), not mixed with IC-100 / 300."""
    return 400 if n == 400 else (n % 100 or 100)


def main():
    src = Path(sys.argv[1]).expanduser()
    out_root = Path(sys.argv[2]).expanduser()
    out = out_root / src.name
    out.mkdir(parents=True, exist_ok=True)
    fixes = (src / "label_fixes.csv").read_text() if (src / "label_fixes.csv").exists() else ""
    here = Path(__file__).resolve().parent
    corr_path = here.parent / "plans" / f"subtle_{src.name}_corrections.csv"
    corr = {}
    if corr_path.exists():
        with open(corr_path, newline="", encoding="utf-8-sig") as fh:
            corr = {r["stem"]: r for r in csv.DictReader(fh)}
    rows, skipped = [], []
    metas = sorted(p for p in src.glob("*.json") if p.name != "session.json")
    for i, mp in enumerate(metas, 1):
        m = json.loads(mp.read_text())
        stem = m.get("stem", mp.stem)
        if not (m.get("checks") or {}).get("pass"):
            skipped.append((stem, "failed checks"))
            continue
        frames = [f for f in FRAMES if (src / f"{stem}_{f}.dng").exists()]
        if "A" not in frames or not (m.get("pose") or {}).get("center_px"):
            skipped.append((stem, "missing DNG or pose"))
            continue
        dst = out / f"{stem}.npz"
        if dst.exists():
            rows.append(None)
            continue
        cx, cy = m["pose"]["center_px"]
        x0, y0 = crop_origin(cx, cy)
        arrays, black = {}, None
        for f in frames:
            raw, bl = read_dng(src / f"{stem}_{f}.dng")
            black = black or bl
            arrays[f] = bin_gray(raw, x0, y0)
            if f in RGB:
                arrays[f + "_rgb"] = bin_rgb(raw, x0, y0)
        chip = m.get("chip", stem.split("_")[0])
        n = int(chip.split("-")[-1])
        grp = group_of(chip, m.get("group"), m.get("kind"))
        step = m.get("step") or {}
        c = corr.get(stem) or {}
        dtype = DEFECT_TYPE.get(n) or c.get("defect_type") or step.get("defect_type") or None
        meta = {
            "stem": stem, "session": m.get("session"), "kind": m.get("kind"), "chip": chip,
            "physical_chip": physical(n), "group": grp, "defect_type": dtype if grp == "defect" else None,
            "level": step.get("level") or None,
            "defect_detail": c.get("detail") or step.get("instruction") or None,
            "step": step or None,
            "orientation": m.get("orientation"), "rep": m.get("rep"), "block": m.get("block"),
            "timestamp": m.get("timestamp"), "relabel_from": m.get("relabel_from"),
            "crop_origin_fullres": [x0, y0], "crop_fullres": CROP, "bin": 2,
            "binning": "gray = R+G1+G2+B (sum of 4); rgb = [R, G1+G2, B]",
            "black_level_per_pixel": black, "black_level_binned_gray": (sum(black) if black else None),
            "exposure_us": {r["frame"]: r.get("ExposureTime") for r in m.get("frames", [])},
            "analogue_gain": {r["frame"]: r.get("AnalogueGain") for r in m.get("frames", [])},
            "colour_gains": m.get("colour_gains"),
            "pose": m.get("pose"), "checks": m.get("checks"),
            "px_per_mm_fullres": (1 / m["pose"]["mm_per_px"]) if m["pose"].get("mm_per_px") else None,
        }
        np.savez_compressed(dst, meta=json.dumps(meta, ensure_ascii=False), **arrays)
        rows.append(stem)
        if i % 10 == 0:
            print(f"{i}/{len(metas)}  {stem}  {dst.stat().st_size/1e6:.1f} MB", flush=True)
    # labels.csv: rebuilt from every npz each time
    allrows = []
    for npz in sorted(out.glob("*.npz")):
        with np.load(npz) as z:
            mt = json.loads(str(z["meta"]))
        c = corr.get(mt["stem"]) or {}
        dtype = c.get("defect_type") or mt.get("defect_type")        # older npz files get the latest corrections too
        detail = c.get("detail") or mt.get("defect_detail") or ""
        pchip = physical(int(mt["chip"].split("-")[-1]))
        allrows.append([mt["stem"], mt["session"], mt["chip"], pchip, mt["group"],
                        dtype or "", mt["orientation"], mt["block"] or "", mt["kind"],
                        npz.name, round(npz.stat().st_size / 1e6, 2), mt.get("level") or "", detail])
    with open(out / "labels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stem", "session", "chip", "physical_chip", "group", "defect_type", "orientation",
                    "block", "kind", "file", "size_mb", "level", "defect_detail"])
        w.writerows(allrows)
    if fixes:
        (out / "label_fixes.csv").write_text(fixes)
    (out / "README.txt").write_text(__doc__ + f"\n{len(allrows)} sets; skipped {len(skipped)}: {skipped[:20]}\n")
    import shutil
    if corr_path.exists():
        shutil.copy(corr_path, out / "step_corrections.csv")
    for extra in ("ici_load.py",):          # the loader travels with the package
        if (here / extra).exists():
            shutil.copy(here / extra, out / extra)
    tot = sum(r[10] for r in allrows)
    print(f"\n✓ {out}: {len(allrows)} sets, {tot/1000:.2f} GB; skipped {len(skipped)}")


if __name__ == "__main__":
    main()
