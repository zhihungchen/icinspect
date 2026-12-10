#!/usr/bin/env bash
# Run on the desktop: sync photos back from the Pi (adds only; never deletes on the Pi).
#   bash tools/sync_captures.sh          # every session
#   bash tools/sync_captures.sh S01      # S01 only
set -euo pipefail
PI=${PI_HOST:-pi@raspberrypi.local}
SRC="~/icinspect/captures/${1:-}"
DST="$HOME/icinspect_data/captures/${1:-}"
mkdir -p "$DST"
rsync -av --progress "$PI:$SRC/" "$DST/"
echo
echo "Sync done → $DST"
# quick check: file counts on both sides
REMOTE=$(ssh "$PI" "find $SRC -type f | wc -l")
LOCAL=$(find "$DST" -type f | wc -l)
echo "$REMOTE files on the Pi, $LOCAL on the desktop"
[ "$LOCAL" -ge "$REMOTE" ] && echo "✓ desktop has every file; old sessions can be cleared on the Pi" \
                           || echo "⚠ desktop has fewer files; do not delete anything on the Pi yet"
