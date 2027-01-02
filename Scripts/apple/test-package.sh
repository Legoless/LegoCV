#!/bin/bash
# Usage: Scripts/apple/test-package.sh <package revision> test -destination 'platform=macOS'
# For devices use build-for-testing -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
revision=${1:?Pass the Git revision containing the Swift package}
shift

# Test the real package without changing the checkout or exposing test-only API.
mkdir -p local
package=$(mktemp -d "$PWD/local/apple-tests.XXXXXXXX")
git archive "$revision" Package.swift Sources Tests | tar -xf - -C "$package"
mkdir "$package/Artifacts"
cp -cR Artifacts/COpenCV.xcframework "$package/Artifacts/"
cp Scripts/apple/Smoke.cpp "$package/Sources/CLegoCV/"
cat >> "$package/Sources/CLegoCV/include/CLegoCV.h" <<'EOF'

#ifdef __cplusplus
extern "C"
#endif
int checkAppleOpenCV(const char* fixture) LCV_NOEXCEPT;
EOF
cat > "$package/Tests/LegoCVTests/AppleSmoke.swift" <<'EOF'
import CLegoCV
import Foundation
import Testing

@Test func bundledCodecsAndModules() throws {
    let fixture = try #require(Bundle.module.url(forResource: "Fixtures/input/scene", withExtension: "lcvf"))
    #expect(checkAppleOpenCV(fixture.path) == 0)
}
EOF

cd "$package"
# Xcode gives packages with multiple products a separate test scheme.
scheme=LegoCV
schemes=$(nice xcodebuild -list -json -scheme "$scheme" -derivedDataPath "$package/dd")
if [[ $schemes == *'"LegoCV-Package"'* ]]; then scheme=LegoCV-Package; fi
# The package's out-of-memory test expects allocation failure to reach OpenCV.
export TEST_RUNNER_ASAN_OPTIONS="allocator_may_return_null=1${TEST_RUNNER_ASAN_OPTIONS:+:$TEST_RUNNER_ASAN_OPTIONS}"
# Keep the package's linker settings intact. Its tests use @testable even in Release.
nice xcodebuild -scheme "$scheme" -derivedDataPath "$package/dd" -jobs 4 \
    -parallel-testing-enabled NO ENABLE_TESTABILITY=YES "$@"
