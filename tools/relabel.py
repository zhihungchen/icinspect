#!/usr/bin/env python3
"""Rename sets captured under the wrong chip ID (run on the Pi, or pipe this script over ssh from the desktop).

Usage (desktop terminal):
  ssh pi@raspberrypi.local python3 - S06 IC-300:IC-281 IC-290:IC-282 < tools/relabel.py
Without --go it only lists what it would do; add --go at the end to apply.

What it does:
- under captures/<session>/, renames <old>_<orient>_r<n>_*.{dng,jpg} and <old>_<orient>_r<n>.json to the new ID
- updates stem, chip, group and frames[].file in the JSON, and records relabeled_from (the old ID)
- stops if the new ID already has files; never overwrites
- leaves old files in rejected/ alone
"""
import json
import sys
from pathlib import Path


def group_of(chip):
    n = int(chip.split("-")[-1])
    if 281 <= n <= 300:
        return "defect"
    if n in {27, 35, 38, 59, 67}:
        return "anomaly_s02"
    if n == 400:
        return "sentinel"
    return "good" if 1 <= n <= 80 else "other"


def main(argv):
    go = "--go" in argv
    args = [a for a in argv if a != "--go"]
    session, pairs = args[0], [a.split(":") for a in args[1:]]
    d = Path.home() / "icinspect" / "captures" / session
    if not d.is_dir():
        sys.exit(f"not found: {d}")
    plan = []
    for old, new in pairs:
        jsons = sorted(d.glob(f"{old}_*.json"))
        if not jsons:
            print(f"⚠ {old}: no sets found")
        for j in jsons:
            stem = j.stem                       # IC-300_000_r1
            nstem = new + stem[len(old):]
            if list(d.glob(f"{nstem}*")):
                sys.exit(f"✗ {nstem} already has files; stopping (no overwrite)")
            files = [f for f in d.glob(f"{stem}_*") if f.is_file()]
            plan.append((j, stem, nstem, old, new, files))
            print(f"{stem} → {nstem} (JSON + {len(files)} image files)")
    if not go:
        print("\n(preview only; add --go at the end to apply)")
        return
    for j, stem, nstem, old, new, files in plan:
        m = json.loads(j.read_text())
        m["relabeled_from"] = {"stem": m.get("stem"), "chip": m.get("chip")}
        m["stem"], m["chip"], m["group"] = nstem, new, group_of(new)
        for fr in m.get("frames") or []:
            if isinstance(fr.get("file"), str) and fr["file"].startswith(stem):
                fr["file"] = nstem + fr["file"][len(stem):]
        for f in files:
            f.rename(f.with_name(nstem + f.name[len(stem):]))
        (d / f"{nstem}.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
        j.unlink()
        print(f"✓ {stem} → {nstem}")
    print("\nDone. manifest.csv is rewritten on the next capture.")


if __name__ == "__main__":
    main(sys.argv[1:])
