import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct PhotoHDRTests {
  @Test func toneMapperFactoriesSettingsAndPixels() throws {
    let hdr = try fixture("photo/hdr")
    let linear = try CV.createTonemap()
    let drago = try CV.createTonemapDrago(gamma: 1, saturation: 0.6, bias: 0.8)
    let reinhard = try CV.createTonemapReinhard()
    let mantiuk = try CV.createTonemapMantiuk()
    func settings() throws -> [Double] {
      try [linear.getGamma(), drago.getSaturation(), drago.getBias(), reinhard.getIntensity(),
           reinhard.getLightAdaptation(), reinhard.getColorAdaptation(), mantiuk.getScale(),
           mantiuk.getSaturation()].map(Double.init)
    }
    let initial = try settings()
    try linear.setGamma(2)
    try drago.setSaturation(0.9)
    try drago.setBias(0.7)
    try reinhard.setIntensity(-0.2)
    try reinhard.setLightAdaptation(0.65)
    try reinhard.setColorAdaptation(0.3)
    try mantiuk.setScale(0.8)
    try mantiuk.setSaturation(0.75)
    try expectNumbers(initial + settings(), "photo/toneSettings")

    try expect(linear.process(hdr), matches: "photo/linear")
    // The local-contrast calculations combine single-precision powers, logs and reductions.
    let floating = Tolerance(maximum: 1e-6, share: 1)
    try expect(drago.process(hdr), matches: "photo/drago", floating)
    try expect(reinhard.process(hdr), matches: "photo/reinhard", floating)
    try expect(mantiuk.process(hdr), matches: "photo/mantiuk", floating)
    try expect(hdr, matches: "photo/hdr")
    #expect(throws: OpenCVError.self) { try linear.process(fixture("photo/input")) }
  }

  @Test func alignmentReturnsAllFramesAndBothBitmaps() throws {
    let src = try fixture("photo/input")
    let gray = try fixture("photo/pivot")
    let align = try CV.createAlignMTB()
    func settings() throws -> [Int] {
      try [align.getMaxBits(), align.getExcludeRange(), align.getCut() ? 1 : 0]
    }
    let defaults = try settings()
    try align.setMaxBits(3)
    try align.setExcludeRange(2)
    try align.setCut(false)
    let shifted = try align.shiftMat(src, shift: Point(x: 2, y: -1))
    try expect(shifted, matches: "photo/shifted")
    let delta = try align.calculateShift(gray, img1: fixture("photo/moved"))
    let values = try defaults + settings() + [delta.x, delta.y]
    try expectNumbers(values.map(Double.init), "photo/alignSettings")
    let bitmaps = try align.computeBitmaps(gray)
    try expect(bitmaps.tb, matches: "photo/threshold")
    try expect(bitmaps.eb, matches: "photo/exclusion")
    let inputs = [shifted, src]
    let times = try Mat(rows: 2, cols: 1, elements: [Float(1), 2])
    let output = try align.process(inputs)
    let timed = try align.process(inputs, times: times, response: Mat())
    try #require(output.count == 2 && timed.count == 2)
    for i in inputs.indices {
      try expect(output[i], matches: "photo/aligned\(i)")
      try expect(timed[i], matches: "photo/aligned\(i)")
    }
    #expect(address(output[1]) != address(src))
    #expect(throws: OpenCVError.self) { try align.calculateShift(gray, img1: src) }
  }

  @Test func calibrationResponseAndRadiance() throws {
    let frames = try (0..<3).map { try fixture("photo/exposure\($0)") }
    let gray = try frames.map { try CV.extractChannel($0, coi: 0) }
    let times = try fixture("photo/times")
    let debevec = try CV.createCalibrateDebevec(samples: 24, lambda: 7, random: true)
    let robertson = try CV.createCalibrateRobertson()
    let mertens = try CV.createMergeMertens(contrastWeight: 1.2, saturationWeight: 0.8, exposureWeight: 0.25)
    func settings() throws -> [Double] {
      try [Double(debevec.getSamples()), Double(debevec.getLambda()), debevec.getRandom() ? 1 : 0,
           Double(robertson.getMaxIter()), Double(robertson.getThreshold()), Double(mertens.getContrastWeight()),
           Double(mertens.getSaturationWeight()), Double(mertens.getExposureWeight())]
    }
    try expectNumbers(settings(), "photo/exposureDefaults")
    try debevec.setSamples(64)
    try debevec.setLambda(5)
    try debevec.setRandom(false)
    try robertson.setMaxIter(3)
    try robertson.setThreshold(0.002)
    try mertens.setContrastWeight(0.7)
    try mertens.setSaturationWeight(1.1)
    try mertens.setExposureWeight(0.4)
    try expectNumbers(settings(), "photo/exposureSettings")

    let curve = try debevec.process(gray, times: times)
    // The single-precision SVD in Debevec calibration differs by up to 0.00084
    // between Accelerate and OpenCV's solver. That error carries into the log merge.
    let solved = Tolerance(maximum: 0.001, share: 1)
    try expect(curve, matches: "photo/debevecCurve", solved)
    let logarithmic = try CV.createMergeDebevec()
    try expect(logarithmic.process(frames, times: times), matches: "photo/logMerge")
    try expect(logarithmic.process(gray, times: times, response: curve), matches: "photo/logCurveMerge", solved)

    // Single-precision exposure weights, radiance sums and pyramid interpolation
    // round differently with fused multiply-add on the two architectures.
    let floating = Tolerance(maximum: 1e-6, share: 1)
    let response = try robertson.process(frames, times: times)
    try expect(response, matches: "photo/robertsonCurve", floating)
    try expect(robertson.getRadiance(), matches: "photo/radiance", floating)
    let irradiance = try CV.createMergeRobertson()
    try expect(irradiance.process(frames, times: times), matches: "photo/linearMerge", floating)
    try expect(irradiance.process(frames, times: times, response: response), matches: "photo/linearCurveMerge", floating)
    try expect(mertens.process([frames[0], frames[2]]), matches: "photo/fusion", floating)

    #expect(throws: OpenCVError.self) { try robertson.process(gray, times: times) }
    #expect(throws: OpenCVError.self) { try debevec.process(gray, times: frames[0]) }
    #expect(throws: OpenCVError.self) { try logarithmic.process([frames[0]], times: times) }
  }
}
