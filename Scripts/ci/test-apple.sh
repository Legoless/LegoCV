#!/bin/bash
# Build without signing for devices and run the complete package on a simulator.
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
# Both operations consume the same test products. Reopening the package by
# scheme for test-without-building can invalidate the test bundle in Xcode 27.3.
products=(-destination "$destination" -testProductsPath "$results/LegoCV.xctestproducts")
"${build[@]}" build-for-testing "${products[@]}"
run=(xcodebuild test-without-building -quiet -parallel-testing-enabled NO "${products[@]}")
"${run[@]}" -enumerate-tests -test-enumeration-style flat \
    -test-enumeration-format json -test-enumeration-output-path "$results/tests.json"
"${run[@]}" -resultBundlePath "$results/report.xcresult"
xcrun xcresulttool get test-results tests --path "$results/report.xcresult" > "$results/report.json"
python3 Scripts/ci/check_results.py xcode "$results" --platform "$platform"
