#!/bin/bash
# Check conformances from outside LegoCV, without @testable or access to the package's internals.
set -euo pipefail
cd "$(dirname "$0")/.."
swift build --target LegoCV -j "${JOBS:-4}"
bin=$(swift build --show-bin-path)
# SwiftPM's native and Swift Build backends put the module map in different places.
map="$bin/CLegoCV.build/module.modulemap"
if [ ! -f "$map" ]; then
  map="$bin/../../Intermediates.noindex/LegoCV.build/${bin##*/}/CLegoCV-t.build/CLegoCV.modulemap"
fi

typecheck() {
  swiftc -typecheck -swift-version 6 -strict-memory-safety -warnings-as-errors \
    -I "$bin" -I "$bin/Modules" -Xcc "-fmodule-map-file=$map" -
}

# A missing module or a broken client invocation must fail the check too.
typecheck <<'SWIFT'
import LegoCV
func read<E: MatElement>(_ image: Mat, as type: E.Type) throws -> E {
  try image.element(at: [0, 0], as: type)
}
let byte: UInt8 = try read(Mat(rows: 1, cols: 1, elements: [200 as UInt8]), as: UInt8.self)
SWIFT

reject() {
  if diagnostics=$(typecheck 2>&1); then
    echo "Unexpectedly accepted a client-defined MatElement" >&2
    exit 1
  fi
  grep -Fq "$1" <<<"$diagnostics" || { echo "$diagnostics" >&2; exit 1; }
}

reject "type 'Animal' does not conform to protocol 'MatElement'" <<'SWIFT'
import LegoCV
enum Animal: UInt8, MatElement {
  case cat, dog
  static var depth: Mat.Depth { .uint8 }
}
SWIFT

reject "initializer is inaccessible" <<'SWIFT'
import LegoCV
enum Animal: UInt8, MatElement {
  case cat, dog
  static var matElementType: MatElementType<Self> { .init(depth: .uint8) }
}
SWIFT

reject "cannot convert return expression" <<'SWIFT'
import LegoCV
enum Animal: UInt8, MatElement {
  case cat, dog
  static var matElementType: MatElementType<Self> { UInt8.matElementType }
}
SWIFT

echo "MatElement accepted UInt8 and rejected all three client conformances."
