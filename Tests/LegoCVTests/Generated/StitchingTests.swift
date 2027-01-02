import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct StitchingTests {
  @Test func signedPyramidPreservesInputAndAllLevels() throws {
    let source = try fixture("stitching/input")
    var pyramid = try CV.detail.createLaplacePyr(source, numLevels: 2)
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
      try timer.process(source, tl: corners[1])
      let prefix = kind == .asIs ? "stitching/full" : "stitching/crop"
      try expect(first, matches: prefix + "0")
      try expect(timer.getDst(), matches: prefix + "1")
      #expect(throws: OpenCVError.self) { try timer.process(mask, mask: mask, tl: corners[1]) }
    }
  }

  @Test func timelapserStartsWithABlankFrame() throws {
    let source = try fixture("stitching/input")
    let corners = [Point(x: -3, y: 2), Point(x: 1, y: 4)]
    let sizes = [Size](repeating: Size(width: 9, height: 7), count: 2)
    for kind in [CV.detail.Timelapser.Kind.asIs, .crop] {
      let timer = try CV.detail.Timelapser.createDefault(kind)
      #expect(throws: OpenCVError.self) { try timer.process(source, tl: corners[0]) }
      #expect(try timer.getDst().isEmpty)
      let full = try fixture(kind == .asIs ? "stitching/full0" : "stitching/crop0")
      // The size stays the same, so OpenCV keeps the pixels of its frame.
      for _ in 0..<2 {
        try timer.initialize(corners, sizes: sizes)
        let blank = try timer.getDst()
        #expect(blank.shape == full.shape && blank.channels == 3 && blank.depth == .int16)
        #expect(try blank.elements(as: Int16.self).allSatisfy { $0 == 0 })
        try timer.process(source, tl: corners[0])
        try expect(timer.getDst(), matches: kind == .asIs ? "stitching/full0" : "stitching/crop0")
      }
      #expect(throws: OpenCVError.self) { try timer.initialize([], sizes: []) }
    }
  }

  @Test func repeatedUMatTransfersReleaseTheirStorage() throws {
    try expectNoLeaks {
      let input = try fixture("stitching/input")
      for _ in 0..<32 {
        var levels = try CV.detail.createLaplacePyr(input, numLevels: 2)
        try CV.detail.restoreImageFromLaplacePyr(&levels)
      }
    }
  }

  @Test func invalidDimensionsAndIncompleteStateThrow() throws {
    let source = try fixture("stitching/input")
    let mask = try Mat(rows: source.rows, cols: source.cols)
    let tiny = try Mat(rows: 1, cols: 1)
    let origin = Point()
    let blender = try CV.detail.Blender.createDefault(.none)
    #expect(throws: OpenCVError.self) { try blender.feed(source, mask: mask, tl: origin) }
    #expect(throws: OpenCVError.self) { try blender.prepare([origin], sizes: []) }
    #expect(throws: OpenCVError.self) { try blender.blend() }
    try blender.prepare(Rect(width: source.cols, height: source.rows))
    #expect(throws: OpenCVError.self) { try blender.feed(source, mask: tiny, tl: origin) }
    #expect(throws: OpenCVError.self) { try blender.feed(source, mask: mask, tl: Point(x: 1, y: 1)) }
    #expect(throws: OpenCVError.self) { try CV.detail.MultiBandBlender(numBands: -1) }
    #expect(throws: OpenCVError.self) { try CV.detail.createLaplacePyr(source, numLevels: -1) }
    var image = source
    #expect(throws: OpenCVError.self) { try CV.detail.normalizeUsingWeightMap(tiny, src: &image) }
    let gain = try CV.detail.GainCompensator()
    #expect(throws: OpenCVError.self) { try gain.feed([origin], images: [source], masks: []) }
    #expect(throws: OpenCVError.self) { try gain.feed([origin], images: [source], masks: [mask]) }
    #expect(throws: OpenCVError.self) { try gain.apply(0, corner: origin, image: &image, mask: mask) }
    #expect(throws: OpenCVError.self) { try CV.detail.BlocksGainCompensator().setBlockSize(0, height: 2) }
    var masks = [tiny]
    let finder = try CV.detail.SeamFinder.createDefault(.voronoi)
    #expect(throws: OpenCVError.self) { try finder.find([source], corners: [origin], masks: &masks) }
    let graph = try CV.detail.GraphCutSeamFinder(costType: .color)
    masks = [mask]
    #expect(throws: OpenCVError.self) { try graph.find([source], corners: [origin], masks: &masks) }
    let stitcher = try Stitcher.create()
    #expect(throws: OpenCVError.self) { try stitcher.composePanorama() }
    #expect(throws: OpenCVError.self) { try stitcher.composePanorama([source]) }
    #expect(throws: OpenCVError.self) { try stitcher.stitch([source, source], masks: masks) }
    var features: [CV.detail.ImageFeatures] = [], pairs: [CV.detail.MatchesInfo] = []
    var cameras: [CV.detail.CameraParams] = []
    #expect(throws: OpenCVError.self) {
      try CV.detail.HomographyBasedEstimator().apply(features, pairwiseMatches: pairs, cameras: &cameras)
    }
    #expect(throws: OpenCVError.self) {
      try CV.detail.leaveBiggestComponent(&features, pairwiseMatches: &pairs, confThreshold: 1)
    }
    #expect(throws: OpenCVError.self) { try CV.detail.matchesGraphAsString(["a"], pairwiseMatches: pairs, confThreshold: 1) }
    try expect(image, matches: "stitching/input")
  }
}
