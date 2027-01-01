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
cp -R Artifacts/COpenCV.xcframework "$package/Artifacts/"
cp Scripts/apple/Smoke.cpp "$package/Sources/CLegoCV/"
cat >> "$package/Sources/CLegoCV/include/CLegoCV.h" <<'EOF'

#ifdef __cplusplus
extern "C"
#endif
int checkAppleOpenCV(void);
EOF
cat > "$package/Tests/LegoCVTests/AppleSmoke.swift" <<'EOF'
import CLegoCV
import Testing

@Test func bundledCodecsAndModules() {
    #expect(checkAppleOpenCV() == 0)
}
EOF

cd "$package"
# Xcode gives packages with multiple products a separate test scheme.
scheme=LegoCV
schemes=$(nice xcodebuild -list -json -scheme "$scheme" -derivedDataPath "$package/dd")
if [[ $schemes == *'"LegoCV-Package"'* ]]; then scheme=LegoCV-Package; fi
# The package uses @testable even in Release. The registry check pulls in AVFoundation.
nice xcodebuild -scheme "$scheme" -derivedDataPath "$package/dd" -jobs 4 \
    -parallel-testing-enabled NO ENABLE_TESTABILITY=YES \
    'OTHER_LDFLAGS=$(inherited) -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework CoreGraphics' \
    "$@"
