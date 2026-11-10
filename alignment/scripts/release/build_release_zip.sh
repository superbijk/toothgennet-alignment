#!/usr/bin/env bash
# Build a release-ready instance.zip for the public toothgennet-alignment repo.
#
# The resulting archive contains everything the public code needs at runtime:
#   - instance/config/               YAML configs
#   - instance/datasets/processed/   canonicalized HDF5 files
#   - instance/sessions/             trained checkpoints, metrics, eval records
#   - instance/analysis/             aggregated CSVs, figures, reports
#
# Excluded (not redistributed):
#   - instance/datasets/base/        raw 3DTeethSeg release (~10 GB, get from the original source)
#   - instance/temp/                 scratch space
#   - instance/pc_compat_runs/       local comparison runs
#   - instance/release/              add-on archives built beside this one
#   - instance/instance.zip          the output of previous runs of this script
#   - Python caches and OS junk
#
# Usage:
#     bash alignment/scripts/release/build_release_zip.sh
#
# Output: <repo_root>/instance/instance.zip

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
INSTANCE_DIR="$PROJECT_ROOT/instance"
OUT_ZIP="$INSTANCE_DIR/instance.zip"

rm -f "$OUT_ZIP"

cd "$PROJECT_ROOT"

if ! command -v zip >/dev/null 2>&1; then
    echo "ERROR: 'zip' command not found. Install it (e.g. 'sudo apt install zip')." >&2
    exit 1
fi

echo "Building $OUT_ZIP from $INSTANCE_DIR ..."
echo

zip -r -q "$OUT_ZIP" instance/ \
    --exclude 'instance/datasets/base/*' \
    --exclude 'instance/datasets/base' \
    --exclude 'instance/temp/*' \
    --exclude 'instance/temp' \
    --exclude 'instance/pc_compat_runs/*' \
    --exclude 'instance/pc_compat_runs' \
    --exclude 'instance/release/*' \
    --exclude 'instance/release' \
    --exclude 'instance/instance.zip' \
    --exclude '*/__pycache__/*' \
    --exclude '*.pyc' \
    --exclude '*.log' \
    --exclude '.DS_Store' \
    --exclude 'Thumbs.db'

SIZE_BYTES=$(stat -c '%s' "$OUT_ZIP" 2>/dev/null || stat -f '%z' "$OUT_ZIP")
SIZE_HUMAN=$(du -h "$OUT_ZIP" | cut -f1)

echo "Done."
echo "  Output : $OUT_ZIP"
echo "  Size   : $SIZE_HUMAN"

GITHUB_LIMIT=$((2 * 1024 * 1024 * 1024))  # 2 GiB
if [ "$SIZE_BYTES" -gt "$GITHUB_LIMIT" ]; then
    echo
    echo "NOTE: archive exceeds GitHub's 2 GB per-file release limit."
    echo "  Options: host on Zenodo / Figshare / OSF and link from the README,"
    echo "  or split per-session bundles manually."
fi
