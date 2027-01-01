#!/bin/bash
# Compile for an unsigned device and run the complete package on one available simulator.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
case "${1:-}" in
    macOS) exec Scripts/ci/test-swift.sh ;;
    iOS|visionOS) ;;
    *) echo "Usage: $0 macOS|iOS|visionOS" >&2; exit 2 ;;
esac
platform=$1
mkdir -p local/ci
results=$(mktemp -d "$PWD/local/ci/$platform.XXXXXXXX")
xcodebuild -version
xcrun simctl list runtimes
destination=$(xcrun simctl list --json | python3 Scripts/ci/simulator.py "$platform")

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
python3 Scripts/ci/check_results.py xcode "$results"
