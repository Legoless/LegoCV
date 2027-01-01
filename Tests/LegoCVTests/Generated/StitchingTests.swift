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

  @Test func invalidDimensionsAndIncompleteStateThrow() throws {
    let source = try fixture("stitching/input")
    let mask = try Mat(rows: source.rows, cols: source.cols)
    let tiny = try Mat(rows: 1, cols: 1)
    let origin = Point()
    let blender = try CV.detail.Blender.createDefault(.none)
    #expect(throws: CVError.self) { try blender.feed(source, mask: mask, tl: origin) }
    #expect(throws: CVError.self) { try blender.prepare([origin], sizes: []) }
    #expect(throws: CVError.self) { try blender.blend() }
    try blender.prepare(Rect(width: source.cols, height: source.rows))
    #expect(throws: CVError.self) { try blender.feed(source, mask: tiny, tl: origin) }
    #expect(throws: CVError.self) { try blender.feed(source, mask: mask, tl: Point(x: 1, y: 1)) }
    #expect(throws: CVError.self) { try CV.detail.MultiBandBlender(num_bands: -1) }
    #expect(throws: CVError.self) { try CV.detail.createLaplacePyr(source, num_levels: -1) }
    var image = source
    #expect(throws: CVError.self) { try CV.detail.normalizeUsingWeightMap(tiny, src: &image) }
    let gain = try CV.detail.GainCompensator()
    #expect(throws: CVError.self) { try gain.feed([origin], images: [source], masks: []) }
    #expect(throws: CVError.self) { try gain.feed([origin], images: [source], masks: [mask]) }
    #expect(throws: CVError.self) { try gain.apply(0, corner: origin, image: &image, mask: mask) }
    #expect(throws: CVError.self) { try CV.detail.BlocksGainCompensator().setBlockSize(0, height: 2) }
    var masks = [tiny]
    let finder = try CV.detail.SeamFinder.createDefault(.voronoi)
    #expect(throws: CVError.self) { try finder.find([source], corners: [origin], masks: &masks) }
    let graph = try CV.detail.GraphCutSeamFinder(cost_type: .color)
    masks = [mask]
    #expect(throws: CVError.self) { try graph.find([source], corners: [origin], masks: &masks) }
    let stitcher = try Stitcher.create()
    #expect(throws: CVError.self) { try stitcher.composePanorama() }
    #expect(throws: CVError.self) { try stitcher.composePanorama([source]) }
    #expect(throws: CVError.self) { try stitcher.stitch([source, source], masks: masks) }
    var features: [CV.detail.ImageFeatures] = [], pairs: [CV.detail.MatchesInfo] = []
    var cameras: [CV.detail.CameraParams] = []
    #expect(throws: CVError.self) {
      try CV.detail.HomographyBasedEstimator().apply(features, pairwise_matches: pairs, cameras: &cameras)
    }
    #expect(throws: CVError.self) {
      try CV.detail.leaveBiggestComponent(&features, pairwise_matches: &pairs, conf_threshold: 1)
    }
    #expect(throws: CVError.self) { try CV.detail.matchesGraphAsString(["a"], pairwise_matches: pairs, conf_threshold: 1) }
    try expect(image, matches: "stitching/input")
  }
}
