import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct StitchingBlendTests {
  private typealias Detail = CV.detail
  private let corners = [Point(x: -3, y: 1), Point(x: 3, y: 3)]

  private func tiles() throws -> [Mat] {
    try [fixture("stitching/tile0"), fixture("stitching/tile1")]
  }

  private func masks() throws -> [Mat] {
    try [fixture("stitching/mask0"), fixture("stitching/mask1")]
  }

  @Test func normalizedWeightsAndAllBlenders() throws {
    let masks = try masks()
    let inputs = try tiles().map { image in
      try Mat(rows: image.rows, cols: image.cols, channels: 3, elements: image.elements(as: UInt8.self).map(Int16.init))
    }
    let feather = try Detail.FeatherBlender()
    let bands = try Detail.MultiBandBlender(tryGpu: false, numBands: 3, weightType: .float32)
    let initial = try [Double(feather.sharpness()), Double(bands.numBands())]
    try feather.setSharpness(0.25)
    try bands.setNumBands(2)
    let maps = try feather.createWeightMaps(masks, corners: corners)
    let bounds = maps.result
    let changed = try [Double(feather.sharpness()), Double(bands.numBands())]
    try expectNumbers(initial + changed + [bounds.x, bounds.y, bounds.width, bounds.height].map(Double.init),
                      "stitching/weights")
    try #require(maps.weightMaps.count == 2)
    for i in inputs.indices { try expect(maps.weightMaps[i], matches: "stitching/weights\(i)") }
    let weight = try Detail.createWeightMap(masks[0], sharpness: 0.25)
    try expect(weight, matches: "stitching/weight")
    var normalized = try fixture("stitching/weighted")
    let original = normalized
    try Detail.normalizeUsingWeightMap(weight, src: &normalized)
    try expect(normalized, matches: "stitching/normalized")
    try expect(original, matches: "stitching/weighted")

    func blend(_ blender: Detail.Blender, _ name: String, useBounds: Bool) throws {
      if useBounds {
        try blender.prepare(bounds)
      } else {
        try blender.prepare(corners, sizes: inputs.map { Size(width: $0.cols, height: $0.rows) })
      }
      for i in inputs.indices { try blender.feed(inputs[i], mask: masks[i], tl: corners[i]) }
      let output = try blender.blend()
      try expect(output.dst, matches: "stitching/" + name)
      try expect(output.dstMask, matches: "stitching/" + name + "Mask")
      #expect(throws: OpenCVError.self) { try blender.blend() }
    }
    try blend(Detail.Blender.createDefault(.none), "simple", useBounds: false)
    try blend(feather, "feather", useBounds: true)
    try blend(bands, "bands", useBounds: false)
    #expect(throws: OpenCVError.self) { try Detail.MultiBandBlender(weightType: .uint8) }
    #expect(throws: OpenCVError.self) { try feather.createWeightMaps(masks, corners: []) }
  }

  @Test func blendersRejectEmptyAreasAndWeightsWithoutAnInverse() throws {
    let origin = [Point()], area = [Size(width: 16, height: 16)]
    let image = try Mat(rows: 16, cols: 16, depth: .int16, channels: 3), mask = try Mat(rows: 16, cols: 16)
    for blender in try [Detail.MultiBandBlender(), Detail.FeatherBlender()] as [Detail.Blender] {
      try blender.prepare(origin, sizes: area)
      expectError(code: Code.assertion, containing: "resultRoi") { try blender.prepare(origin, sizes: [Size()]) }
      // The rejected area doesn't replace the first one.
      try blender.feed(image, mask: mask, tl: Point())
      #expect(try blender.blend().dst.rows == 16)
    }
    // 16-bit weights are divided by the weight plus one.
    let weight = try Mat(rows: 1, cols: 3, elements: [256, -1, 255] as [Int16])
    var source = try Mat(rows: 1, cols: 3, depth: .int16, channels: 3)
    expectError(code: Code.assertion, containing: "== -1") { try Detail.normalizeUsingWeightMap(weight, src: &source) }
  }

  @Test func seamFindersWriteEveryMaskAndPreserveSharedStorage() throws {
    let inputs = try tiles().map { image in
      try Mat(rows: image.rows, cols: image.cols, channels: 3, elements: image.elements(as: UInt8.self).map(Float.init))
    }
    let original = try masks()
    func verify(_ name: String, _ find: ([Mat], [Point], inout [Mat]) throws -> Void) throws {
      var masks = original
      try find(inputs, corners, &masks)
      try #require(masks.count == 2)
      for i in masks.indices {
        try expect(masks[i], matches: "stitching/\(name)\(i)")
        try expect(original[i], matches: "stitching/mask\(i)")
        #expect(address(original[i]) != address(masks[i]))
      }
    }
    try verify("mask", Detail.SeamFinder.createDefault(.none).find)
    try verify("voronoi", Detail.SeamFinder.createDefault(.voronoi).find)
    try verify("defaultDp", Detail.SeamFinder.createDefault(.dp).find)
    let gradient = try Detail.DpSeamFinder(costFunc: "COLOR")
    try gradient.setCostFunction("COLOR_GRAD")
    try verify("gradient", gradient.find)
    let color = try Detail.DpSeamFinder(costFunc: .colorGradient)
    try color.setCostFunction(.color)
    try verify("color", color.find)
    let cut = try Detail.GraphCutSeamFinder(costType: "COST_COLOR", terminalCost: 8000, badRegionPenalty: 550)
    try verify("cut", cut.find)
    try verify("cutGradient", Detail.GraphCutSeamFinder(costType: .colorGradient).find)
    #expect(throws: OpenCVError.self) { try gradient.setCostFunction("invalid") }
    #expect(throws: OpenCVError.self) { try Detail.GraphCutSeamFinder(costType: "invalid") }
  }

  @Test func exposureGainsAndRestoredCompensators() throws {
    let inputs = try tiles(), masks = try masks()
    let none = try Detail.ExposureCompensator.createDefault(.none)
    try none.feed(corners, images: inputs, masks: masks)
    #expect(try none.getMatGains().isEmpty)
    var unchanged = inputs[0]
    try none.apply(0, corner: corners[0], image: &unchanged)
    try expect(unchanged, matches: "stitching/tile0")

    let scalar = try Detail.GainCompensator(nrFeeds: 2)
    let channels = try Detail.ChannelsCompensator()
    let blocks = try Detail.BlocksGainCompensator(blockWidth: 7, blockHeight: 6, nrFeeds: 2)
    let multi = try Detail.BlocksChannelsCompensator(blockWidth: 7, blockHeight: 6)
    func settings() throws -> [Double] {
      let size = try blocks.getBlockSize()
      return try [Double(scalar.getNrFeeds()), scalar.getSimilarityThreshold(), Double(channels.getNrFeeds()),
                  channels.getSimilarityThreshold(), Double(blocks.getNrFeeds()), blocks.getSimilarityThreshold(),
                  Double(size.width), Double(size.height), Double(blocks.getNrGainsFilteringIterations()),
                  scalar.getUpdateGain() ? 1 : 0]
    }
    try expectNumbers(settings(), "stitching/initialGains")
    try scalar.setNrFeeds(3)
    try scalar.setSimilarityThreshold(0.9)
    try channels.setNrFeeds(2)
    try channels.setSimilarityThreshold(0.75)
    try blocks.setNrFeeds(1)
    try blocks.setSimilarityThreshold(0.8)
    try blocks.setBlockSize(6, height: 5)
    try multi.setBlockSize(Size(width: 5, height: 6))
    try blocks.setNrGainsFilteringIterations(1)

    func apply(_ model: Detail.ExposureCompensator, _ kind: Detail.ExposureCompensator.Kind, _ name: String) throws {
      try model.feed(corners, images: inputs, masks: masks)
      try model.setUpdateGain(false)
      var gains = try model.getMatGains()
      try #require(gains.count == 2)
      let restored = try Detail.ExposureCompensator.createDefault(kind)
      try restored.setMatGains(gains)
      for i in inputs.indices {
        let prefix = "stitching/\(name)\(i)"
        // The small least-squares systems for scalar gains differ by about
        // one double-precision ulp. Block gains are stored as identical Floats.
        let tolerance = gains[i].depth == .float64 ? Tolerance(maximum: 1e-14, share: 1) : .exact
        try expect(gains[i], matches: prefix + "Gain", tolerance)
        try CV.setIdentity(&gains[i], s: Scalar(0))
        var image = inputs[i], copy = image
        try model.apply(i, corner: corners[i], image: &image, mask: masks[i])
        try restored.apply(i, corner: corners[i], image: &copy, mask: nil)
        try expect(image, matches: prefix + "Adjusted")
        try expect(copy, matches: prefix + "Adjusted")
        try expect(inputs[i], matches: "stitching/tile\(i)")
        try expect(masks[i], matches: "stitching/mask\(i)")
      }
    }
    try apply(scalar, .gain, "scalar")
    try apply(channels, .channels, "channels")
    try apply(blocks, .gainBlocks, "blocks")
    try apply(multi, .channelsBlocks, "multi")
    try expectNumbers(settings(), "stitching/gains")
    let extra = try Detail.BlocksGainCompensator(blockWidth: 4, blockHeight: 3).getBlockSize()
    let size = try multi.getBlockSize()
    let feeds = try Detail.GainCompensator().getNrFeeds()
    try expectNumbers([extra.width, extra.height, size.width, size.height, feeds].map(Double.init), "stitching/blockSizes")
    #expect(throws: OpenCVError.self) { try scalar.setMatGains(masks) }
  }

  @Test func stitchingChoices() throws {
    try expectMediaEnums([
      Detail.Blender.Kind.multiBand, Detail.ExposureCompensator.Kind.channelsBlocks, Detail.WaveCorrectKind.horizontal,
      Detail.SeamFinder.Kind.voronoi, Detail.DpSeamFinder.CostFunction.colorGradient,
      Detail.GraphCutSeamFinderBase.CostType.color, Detail.Timelapser.Kind.crop
    ], "stitching/options")
  }
}
