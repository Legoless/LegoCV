#!/usr/bin/env bash
# Exercise the artifact as a SwiftPM dependency in unmodified Swift images.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
bundle=$PWD/Artifacts/COpenCV.artifactbundle
if [[ ! -f $bundle/info.json ]]; then
    echo "Run Scripts/build-opencv-linux.sh first" >&2
    exit 1
fi

mkdir -p local/linux
work=$(mktemp -d "$PWD/local/linux/test.XXXXXXXX")
mkdir -p "$work/Bridge/include" "$work/Tests"
cp Scripts/linux/Smoke.cpp "$work/Bridge/"
cp Scripts/linux/Smoke.swift "$work/Tests/"
cat > "$work/Bridge/include/Bridge.h" <<'EOF'
#ifdef __cplusplus
extern "C" {
#endif
int gray(int empty);
int corners(void);
int roundTrip(const char *extension);
int rotation(void);
int bounds(void);
int blob(void);
int backends(void);
#ifdef __cplusplus
}
#endif
EOF
cat > "$work/Package.swift" <<'EOF'
// swift-tools-version: 6.2
import PackageDescription
let package = Package(
  name: "LinuxSmoke",
  targets: [
    .binaryTarget(name: "COpenCV", path: "COpenCV.artifactbundle"),
    .target(name: "Bridge", dependencies: ["COpenCV"], path: "Bridge",
            linkerSettings: [.linkedLibrary("stdc++"), .linkedLibrary("m")]),
    .testTarget(name: "SmokeTests", dependencies: ["Bridge"], path: "Tests"),
  ],
  cxxLanguageStandard: .cxx17
)
EOF

# The test binary only pulls in the objects it uses. Linking the whole archive
# into a shared object checks that every symbol resolves against this image's
# C and C++ runtimes, and shows the newest symbol versions it binds to there.
cat > "$work/check.sh" <<'EOF'
set -euo pipefail
arch=$1
swift test -j 2 --scratch-path ".build-$arch"
clang++ -shared -Wl,-z,defs -Wl,--whole-archive "COpenCV.artifactbundle/$(uname -m)/libCOpenCV.a" \
    -Wl,--no-whole-archive -lm -o ".build-$arch/audit.so"
readelf -W --version-info ".build-$arch/audit.so" | grep -oE '(GLIBCXX|GLIBC|CXXABI)_[0-9.]+' |
    sort -Vu | awk -F_ '{ max[$1]=$0 } END { print "Whole archive needs", max["GLIBC"], max["GLIBCXX"], max["CXXABI"] }'
EOF

for arch in arm64 amd64; do
    echo "Testing linux/$arch"
    docker run --rm --network none --platform "linux/$arch" \
        --user "$(id -u):$(id -g)" -e HOME=/package -w /package \
        -v "$work:/package" -v "$bundle:/package/COpenCV.artifactbundle:ro" \
        "swift:${SWIFT_TAG:-6.4.4-jammy}" bash check.sh "$arch"
done
