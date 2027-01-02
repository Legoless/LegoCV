import CLegoCVTesting
import Testing
@testable import LegoCV

extension PreconditionTests {
  @Test func graphAndRotationDimensions() throws {
    let paths = ["left", "right"]
    rejected { _ = try CV.detail.matchesGraphAsString(paths, pairwiseMatches: [], confThreshold: 1) }
    let entry = CV.detail.MatchesInfo(matches: [], inliersMask: [], H: Mat(), confidence: 2)
    let graph = try CV.detail.matchesGraphAsString(paths, pairwiseMatches: Array(repeating: entry, count: 4),
                                                   confThreshold: 1)
    #expect(graph.contains("\"left\" -- \"right\""))
    let eye = try Mat(rows: 3, cols: 3, elements: [Float(1), 0, 0, 0, 1, 0, 0, 0, 1])
    let vector = try Mat(rows: 3, cols: 1, elements: [Float(0), 0, 1])
    var rotations = [eye, vector, eye]
    rejected { try CV.detail.waveCorrect(&rotations, kind: .auto) }
    rotations = [eye, eye, eye]
    try CV.detail.waveCorrect(&rotations, kind: .auto)
    #expect(rotations.count == 3 && rotations.allSatisfy { $0.shape == [3, 3] })
    let warper = try PyRotationWarper(type: "plane", scale: 1)
    #expect(try warper.warpPoint(Point2f(x: 1, y: 2), K: eye, R: eye) == Point2f(x: 1, y: 2))
  }

  @Test func compensationRequiresAGainForTheIndex() throws {
    let origin = Point(), mask = try ones(4, 4)
    var image = try Mat(rows: 4, cols: 4, channels: 3, elements: [UInt8](repeating: 40, count: 48))
    let gain = try CV.detail.ExposureCompensator.createDefault(.gain)
    rejected { try gain.apply(0, corner: origin, image: &image, mask: mask) }
    try gain.setMatGains([Mat(rows: 1, cols: 1, elements: [Double(1)]), Mat(rows: 1, cols: 1, elements: [Double(2)])])
    for index in [-1, 2] { rejected { try gain.apply(index, corner: origin, image: &image, mask: mask) } }
    try gain.apply(1, corner: origin, image: &image, mask: mask)
    #expect(try image.elements() == [UInt8](repeating: 80, count: 48))
    try CV.detail.ExposureCompensator.createDefault(.none).apply(0, corner: origin, image: &image, mask: mask)
    #expect(try image.elements() == [UInt8](repeating: 80, count: 48))
  }

  @Test func blenderUsesThePreparedAreaOnce() throws {
    let origin = Point(x: 7, y: -2), size = Size(width: 8, height: 6)
    let image = try Mat(rows: 6, cols: 8, channels: 3, elements: [Int16](repeating: 7, count: 144))
    let mask = try Mat(rows: 6, cols: 8, elements: [UInt8](repeating: 255, count: 48))
    let blender = try CV.detail.Blender.createDefault(.none)
    var result = Mat(), selection = Mat()
    rejected { try blender.feed(image, mask: mask, tl: origin) }
    rejected { try blender.blend(into: &result, dstMask: &selection) }
    rejected { try blender.prepare(Rect()) }
    rejected { try blender.prepare([origin], sizes: []) }
    try blender.prepare(Rect(x: origin.x, y: origin.y, width: size.width, height: size.height))
    rejected { try blender.feed(image, mask: ones(5, 8), tl: origin) }
    rejected { try blender.feed(image, mask: mask, tl: Point(x: 8, y: -2)) }
    try blender.feed(image, mask: mask, tl: origin)
    try blender.blend(into: &result, dstMask: &selection)
    #expect(try result.elements(as: Int16.self) == image.elements())
    #expect(try selection.elements(as: UInt8.self) == mask.elements())
    rejected { try blender.feed(image, mask: mask, tl: origin) }
    rejected { try blender.blend(into: &result, dstMask: &selection) }
    try blender.prepare([origin], sizes: [size])
    try blender.feed(image, mask: mask, tl: origin)
    try blender.blend(into: &result, dstMask: &selection)
    #expect(result.shape == image.shape)
  }

  @Test func failedPreparationDoesNotKeepTheOldBlenderBounds() throws {
    let area = Rect(x: 0, y: 0, width: 6, height: 4)
    for corners in [false, true] {
      let blender = try CV.detail.Blender.createDefault(.none)
      try blender.prepare(area)
      func resize() throws {
        if corners {
          try blender.prepare([Point()], sizes: [Size(width: 8, height: 9)])
        } else {
          try blender.prepare(Rect(x: 0, y: 0, width: 8, height: 9))
        }
      }
      // UMat can report allocation failure as an assertion in its allocator.
      do {
        lcvt_fail_allocations(true)
        defer { lcvt_fail_allocations(false) }
        refused { try resize() }
      }
      rejected { _ = try blender.blend() }
      try resize()
      let blank = try blender.blend()
      #expect(try blank.dst.elements(as: Int16.self).allSatisfy { $0 == 0 })
      #expect(blank.dst.shape == [9, 8])
    }
  }

  private func overlappingFrames() throws -> [Mat] {
    var pixels = [UInt8]()
    var state: UInt32 = 783
    for y in 0..<112 {
      for x in 0..<168 {
        state = 1_664_525 &* state &+ 1_013_904_223
        let value = Int(state >> 24)
        pixels += [UInt8(value), UInt8(truncatingIfNeeded: value + 2 * x), UInt8(truncatingIfNeeded: 2 * y + value)]
      }
    }
    let picture = try Mat(rows: 112, cols: 168, channels: 3, elements: pixels)
    return try [picture.region(rows: 0..<112, cols: 0..<128).copy(), picture.region(rows: 0..<112, cols: 40..<168).copy()]
  }

  @Test func panoramaRequiresASuccessfulEstimateAndFreshSeamImages() throws {
    let images = try overlappingFrames()
    let mask = try Mat(rows: 112, cols: 128, elements: [UInt8](repeating: 255, count: 112 * 128))
    let stitcher = try Stitcher.create(mode: .scans)
    try stitcher.setRegistrationResol(0.25)
    try stitcher.setSeamEstimationResol(0.18)
    try stitcher.setCompositingResol(0.12)
    try stitcher.setPanoConfidenceThresh(0.5)
    try stitcher.setInterpolationFlags(.nearest)
    try stitcher.setWaveCorrection(false)
    rejected { _ = try stitcher.composePanorama() }
    rejected { _ = try stitcher.composePanorama(images) }
    rejected { _ = try stitcher.estimateTransform(images, masks: [mask]) }
    rejected { _ = try stitcher.estimateTransform(images, masks: [mask, images[1]]) }
    rejected { _ = try stitcher.stitch(images, masks: [mask]) }
    rejected { _ = try stitcher.stitch(images, masks: [mask, ones(1, 1)]) }
    try CV.setRNGSeed(823)
    try #require(try stitcher.estimateTransform(images, masks: [mask, mask]) == .ok)
    let first = try stitcher.composePanorama()
    #expect(first.result == .ok && !first.pano.isEmpty)
    rejected { _ = try stitcher.composePanorama() }
    rejected { _ = try stitcher.composePanorama([]) }
    rejected { _ = try stitcher.composePanorama([images[0]]) }
    #expect(try stitcher.composePanorama(images).result == .ok)
    #expect(try stitcher.estimateTransform([images[0]]) != .ok)
    rejected { _ = try stitcher.composePanorama(images) }
    try CV.setRNGSeed(823)
    #expect(try stitcher.stitch(images, masks: [mask, mask]).result == .ok)
    rejected { _ = try stitcher.composePanorama() }
    #expect(try stitcher.composePanorama(images).result == .ok)
    #expect(try stitcher.stitch([images[0]]).result != .ok)
    rejected { _ = try stitcher.composePanorama(images) }
  }
}
