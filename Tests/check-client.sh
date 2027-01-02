#!/bin/bash
# What code outside the package can and cannot write.
set -euo pipefail
cd "$(dirname "$0")/.."
swift build --target LegoCV -j "${JOBS:-4}"
bin=$(swift build --show-bin-path)
map="$PWD/Sources/CLegoCV/include/module.modulemap"

typecheck() {
  { echo "import LegoCV"; cat; } | swiftc -typecheck -swift-version 6 -strict-memory-safety -warnings-as-errors \
    -I "$bin" -I "$bin/Modules" -Xcc "-fmodule-map-file=$map" -
}

accept() { typecheck <<<"$1" || { echo "Did not compile: $1" >&2; exit 1; }; }
reject() {
  if diagnostics=$(typecheck <<<"$1" 2>&1); then echo "Unexpectedly compiled: $1" >&2; exit 1; fi
  # Any other error would hide that the code is valid.
  grep -Eq "error: ($2)" <<<"$diagnostics" || { echo "$diagnostics" >&2; exit 1; }
}

# An initializer makes a C++ object of its own class. If Swift let CharucoBoard inherit the one of
# Board, CharucoBoard's methods would read past the end of a Board.
initializer="extra argument|incorrect argument label|argument passed to call that takes no arguments|'[A-Za-z_0-9]+' initializer is inaccessible"
let="let dictionary = try CV.aruco.getPredefinedDictionary(.dict4x4_50);"
size="size: Size(width: 3, height: 4)"
accept "$let _ = try CV.aruco.Board(objPoints: [], dictionary: dictionary, ids: Mat())"
accept "$let _ = try CV.aruco.CharucoBoard($size, squareLength: 1, markerLength: 0.5, dictionary: dictionary)"
accept "$let _ = try CV.aruco.GridBoard($size, markerLength: 1, markerSeparation: 0.5, dictionary: dictionary)"
accept "_ = try CV.detail.BestOf2NearestMatcher(matchesConfidenceThresh: 3)"
accept "_ = try CV.detail.BestOf2NearestRangeMatcher()"
accept "_ = try CV.detail.AffineBestOf2NearestMatcher()"
accept '_ = try CV.dnn.TextDetectionModel_DB(model: "")'

reject "$let _ = try CV.aruco.CharucoBoard(objPoints: [], dictionary: dictionary, ids: Mat())" "$initializer"
reject "$let _ = try CV.aruco.GridBoard(objPoints: [], dictionary: dictionary, ids: Mat())" "$initializer"
reject "_ = try CV.detail.BestOf2NearestRangeMatcher(matchesConfidenceThresh: 3)" "$initializer"
reject "_ = try CV.detail.AffineBestOf2NearestMatcher(matchesConfidenceThresh: 3)" "$initializer"
reject '_ = try CV.dnn.TextDetectionModel(model: "")' "$initializer"

# A later OpenCV release can add constants, so a switch over the ones of today needs `@unknown default`.
cases="case .meanC: 1; case .gaussianC: 2; case .other: 3"
accept "func f(_ type: AdaptiveThresholdTypes) -> Int { switch type { $cases; @unknown default: 4 } }"
reject "func f(_ type: AdaptiveThresholdTypes) -> Int { switch type { $cases } }" "switch covers known cases"

# Providing keypoints selects the C++ flag. The other overload always detects its own.
accept 'var points = [KeyPoint](); _ = try ORB.create().detectAndCompute(Mat(), keypoints: &points)'
reject '_ = try ORB.create().detectAndCompute(Mat(), mask: nil, useProvidedKeypoints: true)' "extra argument|no exact matches"

pose="Mat(), imagePoints: Mat(), cameraMatrix: Mat(), distCoeffs: Mat()"
accept "var r = Mat(), t = Mat(); _ = try CV.solvePnP($pose, rvec: &r, tvec: &t)"
reject "_ = try CV.solvePnP($pose, useExtrinsicGuess: true)" "extra argument|no exact matches"

# Only the point-cloud factories produce initialized octrees.
accept '_ = try Octree.createWithDepth(4, pointCloud: Mat()); _ = try Octree.createWithResolution(1, pointCloud: Mat())'
reject '_ = try Octree.createWithDepth(4, size: 2)' 'incorrect argument label|extra argument'
reject '_ = try Octree.createWithResolution(1, size: 2)' 'incorrect argument label|extra argument'
accept '_ = try PyRotationWarper(type: "plane", scale: 1)'
reject '_ = try PyRotationWarper()' 'missing argument|missing arguments'

# Reading accepts a combination of modes. A cloning method or a writer key is a single choice.
accept 'let modes: ImreadModes = [.color, .ignoreOrientation]'
reject 'let method: SeamlessCloneFlags = [.normalClone, .mixedClone]' "cannot convert value of type|cannot assign value of type"
reject 'let key: ImwriteFlags = [.jpegQuality, .jpegProgressive]' "cannot convert value of type|cannot assign value of type"

echo "Client code compiles as intended."
