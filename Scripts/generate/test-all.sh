#!/bin/bash
# Compile and link a scratch copy of the package against all the configured headers.
# This leaves both the selected bindings and the OpenCV checkout unchanged.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
jobs="${JOBS:-6}"
mkdir -p local
trial=$(mktemp -d "$PWD/local/generator.XXXXXXXX")
trap 'rm -rf "$trial"' EXIT
cp -R Package.swift Sources Tests "$trial/"
ln -s "$PWD/Artifacts" "$trial/Artifacts"
cp Scripts/generate/tests/OtherModules.swift "$trial/Tests/LegoCVTests/Generated/"
nice Scripts/generate/generate.py --modules all --output "$trial"
nice Scripts/generate/generate.py --modules all --output "$trial" --check

cd "$trial"
nice swift test -j "$jobs" -Xswiftc -warnings-as-errors -Xcc -Werror "$@"
