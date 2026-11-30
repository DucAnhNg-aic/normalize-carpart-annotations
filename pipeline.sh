#!/bin/bash
# Pipeline wrapper
# Default paths (can be overridden via positional arguments: bash pipeline.sh [OLD_PATH] [NEW_PATH])
# Stops at the first failing step so later steps never run on un-normalized data.
set -e
trap 'echo "PIPELINE: STOPPED - step failed (exit $?) at line $LINENO. Fix the error above, then rerun." >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OLD_PATH="${1:-/home/ubuntu/ducanh/TRAIN_DATA/CarPartSegTrainYOLO}"
NEW_PATH="${2:-/home/ubuntu/ducanh/New-Data}"

echo "PIPELINE: Using paths"
echo "  OLD_PATH = $OLD_PATH"
echo "  NEW_PATH = $NEW_PATH"
echo "----------------------"

# Download images (operates on NEW_PATH)
echo "PIPELINE: Downloading images..."
(cd "$NEW_PATH" && python3 download_images.py)

# Normalize annotations (operates on NEW_PATH)
python3 "$SCRIPT_DIR/normalize/normalize_annotations_yolo.py" --root-dir "$NEW_PATH" --reference-yaml "$OLD_PATH/data.yaml"


# Compare
bash "$SCRIPT_DIR/compare/compare_yolo.sh" "$OLD_PATH" "$NEW_PATH"

# Sync
# bash "$SCRIPT_DIR/sync/sync_yolo.sh" "$OLD_PATH" "$NEW_PATH"

# Remove images listed in a del-* export (pixel-matched, moved to _sync_backup/)
# python3 "$SCRIPT_DIR/delete/remove_yolo.py" --old "$OLD_PATH" --remove-set "$NEW_PATH" [--deep] [--yes]
