#!/bin/bash
# Compile for an unsigned device and run the complete package on one available simulator.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
case "${1:-}" in
    macOS) exec Scripts/ci/test-swift.sh ;;
    iOS) device=iPhone ;;
    visionOS) device='Apple Vision Pro' ;;
    *) echo "Usage: $0 macOS|iOS|visionOS" >&2; exit 2 ;;
esac
platform=$1
mkdir -p local/ci
results=$(mktemp -d "$PWD/local/ci/$platform.XXXXXXXX")
xcodebuild -version
# Pick by runtime and device family. Simulator names and available runtimes change with the image.
xcrun simctl list devices available --json > "$results/devices.json"
destination=$(python3 - "$results/devices.json" "$platform" "$device" <<'PY'
import json
import sys

path, platform, family = sys.argv[1:]
with open(path) as file:
    devices = json.load(file)["devices"]
prefix = "com.apple.CoreSimulator.SimRuntime." + platform + "-"
choices = [(tuple(map(int, runtime[len(prefix):].split("-"))), device["name"], device["udid"])
           for runtime, models in devices.items() if runtime.startswith(prefix)
           for device in models if device["name"].startswith(family)]
if not choices:
    sys.exit(f"No available {family} simulator for {platform}")
version, name, udid = max(choices)
print(f"{name}, {platform} {'.'.join(map(str, version))}", file=sys.stderr)
print(f"platform={platform} Simulator,id={udid}")
PY
)

build=(xcodebuild -scheme LegoCV-Package -derivedDataPath "$PWD/local/ci/dd-$platform"
       -jobs "${JOBS:-3}" -quiet -parallel-testing-enabled NO
       SWIFT_TREAT_WARNINGS_AS_ERRORS=YES GCC_TREAT_WARNINGS_AS_ERRORS=YES)
"${build[@]}" build-for-testing -destination "generic/platform=$platform" CODE_SIGNING_ALLOWED=NO
build+=(-destination "$destination")
"${build[@]}" build-for-testing
"${build[@]}" test-without-building -enumerate-tests -test-enumeration-style flat \
    -test-enumeration-format json -test-enumeration-output-path "$results/tests.json"
"${build[@]}" test-without-building -resultBundlePath "$results/report.xcresult"
xcrun xcresulttool get test-results tests --path "$results/report.xcresult" > "$results/report.json"
python3 Scripts/ci/check_results.py xcode "$results/tests.json" "$results/report.json"
