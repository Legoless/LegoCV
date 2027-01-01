#!/bin/bash
# Run in the package root on macOS, or inside the Swift container on Linux.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
base="${LCV_CHECK_DIR:-$PWD/local}"
mkdir -p "$base"
trial=$(mktemp -d "$base/inputs.XXXXXXXX")
trap 'rm -rf "$trial"' EXIT
cp -R Package.swift Sources Tests "$trial/"
ln -s "$PWD/Artifacts" "$trial/Artifacts"
Scripts/generate/generate.py --input-checks --output "$trial"
python3 Scripts/generate/check_inputs.py "$trial"
