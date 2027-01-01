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

# Pulling in videoio also brings in Apple's capture backend.
cd "$trial"
if [[ "$(uname -s)" == Darwin ]]; then
  set -- -Xlinker -framework -Xlinker AVFoundation -Xlinker -framework -Xlinker CoreMedia \
         -Xlinker -framework -Xlinker CoreVideo -Xlinker -framework -Xlinker CoreGraphics
fi
nice swift test -j "$jobs" -Xswiftc -warnings-as-errors -Xcc -Werror "$@"
