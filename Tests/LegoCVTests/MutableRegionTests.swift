import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct MutableRegionTests {
  @Test func maskedOutputAndEscapingValues() throws {
    let source = try fixture("input/scene")
    var image = try source.region(rows: 2..<10, cols: 5..<16)
    let before = image
    let patch = try source.region(rows: 19..<22, cols: 14..<19)
    let mask = try Mat(rows: 3, cols: 5, elements: [UInt8(0), 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0])
    let saved = try image.withMutableRegion(rows: 1..<4, cols: 4..<9) { region in
      try CV.copyTo(patch, mask: mask, into: &region)
      return region
    }
    try expect(image, matches: "core/region")
    try image.withMutableRegion(rows: 1..<4, cols: 4..<9) { region in
      try CV.flip(patch, flipCode: 1, into: &region)
    }
    try expect(image, matches: "core/replacedRegion")
    try expect(saved, matches: "core/savedRegion")
    try expect(before, matches: "core/beforeRegion")
    try expect(source, matches: "input/scene")
  }

  @Test func failureLeavesTheParentAlone() throws {
    enum Stop: Error { case cancelled }
    var image = try counting(rows: 5, cols: 7)
    let before = try image.elements(as: UInt8.self)
    #expect(throws: Stop.self) {
      try image.withMutableRegion(rows: 1..<3, cols: 3..<6) { region in
        try region.setElement(UInt8(55), at: [0, 1])
        throw Stop.cancelled
      }
    }
    #expect(throws: OpenCVError.self) {
      try image.withMutableRegion(rows: 1..<6, cols: 3..<6) { _ in Issue.record("Invalid bounds reached the body") }
    }
    for value in [try Mat(rows: 3, cols: 2), try Mat(rows: 2, cols: 3, depth: .int8),
                  try Mat(rows: 2, cols: 3, channels: 2), try Mat(shape: [1, 2, 3])] {
      #expect(throws: OpenCVError.self) {
        try image.withMutableRegion(rows: 1..<3, cols: 3..<6) { $0 = value }
      }
    }
    try image.withMutableRegion(rows: 3..<3, cols: 1..<5) { #expect($0.isEmpty) }
    #expect(try image.elements(as: UInt8.self) == before)
  }

  @Test func overlappingRegionsAndLifetime() throws {
    try expectNoLeaks {
      for _ in 0..<32 {
        var image = try counting(rows: 4, cols: 7, channels: 2)
        let source = try image.region(rows: 0..<3, cols: 1..<6)
        try image.withMutableRegion(rows: 1..<4, cols: 2..<7) { $0 = source }
        try expect(image, matches: "core/overlappingRegion")
      }
    }
  }
}
