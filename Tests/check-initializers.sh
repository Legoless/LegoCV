#!/bin/bash
# An initializer makes a C++ object of its own class. If Swift let CharucoBoard inherit the one of
# Board, CharucoBoard's methods would read past the end of a Board.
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
  # Any other error would hide that the initializer exists.
  grep -Eq "error: (extra argument|incorrect argument label|argument passed to call that takes no arguments|'[A-Za-z_0-9]+' initializer is inaccessible)" \
    <<<"$diagnostics" || { echo "$diagnostics" >&2; exit 1; }
}

let="let dictionary = try CV.aruco.getPredefinedDictionary(.dict4x4_50);"
size="size: Size(width: 3, height: 4)"
accept "$let _ = try CV.aruco.Board(objPoints: [], dictionary: dictionary, ids: Mat())"
accept "$let _ = try CV.aruco.CharucoBoard($size, squareLength: 1, markerLength: 0.5, dictionary: dictionary)"
accept "$let _ = try CV.aruco.GridBoard($size, markerLength: 1, markerSeparation: 0.5, dictionary: dictionary)"
accept "_ = try CV.detail.BestOf2NearestMatcher(matches_confidence_thresh: 3)"
accept "_ = try CV.detail.BestOf2NearestRangeMatcher()"
accept "_ = try CV.detail.AffineBestOf2NearestMatcher()"
accept '_ = try CV.dnn.TextDetectionModel_DB(model: "")'

reject "$let _ = try CV.aruco.CharucoBoard(objPoints: [], dictionary: dictionary, ids: Mat())"
reject "$let _ = try CV.aruco.GridBoard(objPoints: [], dictionary: dictionary, ids: Mat())"
reject "_ = try CV.detail.BestOf2NearestRangeMatcher(matches_confidence_thresh: 3)"
reject "_ = try CV.detail.AffineBestOf2NearestMatcher(matches_confidence_thresh: 3)"
reject '_ = try CV.dnn.TextDetectionModel(model: "")'

echo "Every initializer belongs to one class."
