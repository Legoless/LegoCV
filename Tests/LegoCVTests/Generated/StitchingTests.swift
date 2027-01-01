import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct StitchingTests {
  @Test func signedPyramidPreservesInputAndAllLevels() throws {
    let source = try fixture("stitching/input")
    var pyramid = try CV.detail.createLaplacePyr(source, num_levels: 2)
    try #require(pyramid.count == 3)
    let original = pyramid
    try CV.detail.restoreImageFromLaplacePyr(&pyramid)
    try #require(pyramid.count == original.count)
    try expect(source, matches: "stitching/input")
    for index in pyramid.indices {
      try expect(original[index], matches: "stitching/level\(index)")
      try expect(pyramid[index], matches: "stitching/restored\(index)")
    }
  }

  @Test func timelapserSnapshotsSurviveTheNextFrame() throws {
    let source = try fixture("stitching/input")
    let mask = try Mat(rows: 7, cols: 9, elements: [UInt8](repeating: 255, count: 63))
    let corners = [Point(x: -3, y: 2), Point(x: 1, y: 4)]
    for kind in [CV.detail.Timelapser.Kind.asIs, .crop] {
      let timer = try CV.detail.Timelapser.createDefault(kind)
      try timer.initialize(corners, sizes: [Size](repeating: Size(width: 9, height: 7), count: 2))
      try timer.process(source, mask: mask, tl: corners[0])
      let first = try timer.getDst()
      try timer.process(source, mask: mask, tl: corners[1])
      let prefix = kind == .asIs ? "stitching/full" : "stitching/crop"
      try expect(first, matches: prefix + "0")
      try expect(timer.getDst(), matches: prefix + "1")
      #expect(throws: CVError.self) { try timer.process(mask, mask: mask, tl: corners[1]) }
    }
  }

  @Test func repeatedUMatTransfersReleaseTheirStorage() throws {
    try expectNoLeaks {
      let input = try fixture("stitching/input")
      for _ in 0..<32 {
        var levels = try CV.detail.createLaplacePyr(input, num_levels: 2)
        try CV.detail.restoreImageFromLaplacePyr(&levels)
      }
    }
  }
}
