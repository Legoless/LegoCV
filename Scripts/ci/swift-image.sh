#!/bin/bash
# Use the same multi-architecture Swift image for compilation and tests.
set -euo pipefail
image=$(sed -n 's/^image=//p' Scripts/build-opencv-linux.sh)
if ! [[ "$image" =~ ^swift:[a-z0-9.-]+@sha256:[0-9a-f]{64}$ ]]; then
    echo "Expected one pinned Swift image in Scripts/build-opencv-linux.sh" >&2
    exit 1
fi
echo "$image"
