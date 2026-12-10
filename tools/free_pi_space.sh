#!/usr/bin/env bash
# Run on the desktop: sync the Pi's photos back, confirm every file arrived, and only then delete the images on the Pi.
#   bash tools/free_pi_space.sh S04 T04
#
# Deletes only *.dng and *.jpg on the Pi; keeps *.json, manifest.csv, session.json
# → panel progress (read from the JSON), calibration, plan and baseline are untouched, so capture can continue.
set -euo pipefail
PI=${PI_HOST:-pi@raspberrypi.local}
[ $# -ge 1 ] || { echo "usage: $0 S04 [T04 ...]"; exit 1; }
for S in "$@"; do
  SRC="~/icinspect/captures/$S"
  DST="$HOME/icinspect_data/captures/$S"
  echo "== $S: syncing to $DST"
  mkdir -p "$DST"
  rsync -a --progress "$PI:$SRC/" "$DST/"
  # compare again (names and sizes only): anything left to transfer means it is not complete → do not delete
  MISSING=$(rsync -an --size-only --out-format='%n' "$PI:$SRC/" "$DST/" | grep -v '/$' || true)
  if [ -n "$MISSING" ]; then
    echo "⚠ $S still has files not on the desktop; not deleting this session:"
    echo "$MISSING" | head
    continue
  fi
  N=$(ssh "$PI" "find $SRC -type f \\( -name '*.dng' -o -name '*.jpg' \\) | wc -l")
  ssh "$PI" "find $SRC -type f \\( -name '*.dng' -o -name '*.jpg' \\) -delete"
  echo "✓ $S: desktop has every file; deleted $N DNG/JPG on the Pi (JSON, manifest, session.json kept)"
done
echo
echo "Free space on the Pi:"
ssh "$PI" "df -h ~ | tail -1"
