#!/bin/bash
# Run in the package root on macOS, or inside the Swift container on Linux.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
base="${LCV_CHECK_DIR:-$PWD/local}"
mkdir -p "$base"
trial=$(mktemp -d "$base/inputs.XXXXXXXX")
cleanup() {
    local status=$?
    trap '' INT TERM
    if [[ $status == 130 || $status == 143 ]]; then
        # The build service can finish writing its records after SwiftPM exits.
        for attempt in 1 2 3 4 5; do
            rm -rf "$trial" 2>/dev/null || true
            sleep 0.5
            [[ -e "$trial" ]] || return 0
        done
    fi
    rm -rf "$trial"
}
trap cleanup EXIT
cp -R Package.swift Sources Tests "$trial/"
ln -s "$PWD/Artifacts" "$trial/Artifacts"
Scripts/generate/generate.py --input-checks --output "$trial"
python3 Scripts/generate/check_inputs.py "$trial"
