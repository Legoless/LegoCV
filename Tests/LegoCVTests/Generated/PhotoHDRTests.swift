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

    // Fusion has the exposure arguments of the other merges and ignores them.
    let ignored = try Mat(rows: 2, cols: 1, elements: [0.25, 1.0])
    try expect(mertens.process([frames[0], frames[2]], times: ignored, response: Mat()), matches: "photo/fusion", floating)

    #expect(throws: OpenCVError.self) { try robertson.process(gray, times: times) }
    #expect(throws: OpenCVError.self) { try debevec.process(gray, times: frames[0]) }
    #expect(throws: OpenCVError.self) { try logarithmic.process([frames[0]], times: times) }
  }

  /// The calibrations step through the pixels of an image as if its rows had no padding.
  @Test func calibrationAcceptsRegions() throws {
    let frames = try (0..<3).map { try fixture("photo/exposure\($0)") }
    let regions = try frames.map { frame in
      try CV.copyMakeBorder(frame, top: 1, bottom: 2, left: 3, right: 1, borderType: .constant, value: Scalar(7, 99, 200))
        .region(rows: 1..<(1 + frame.rows), cols: 3..<(3 + frame.cols))
    }
    #expect(regions[0].bytesPerRow > frames[0].bytesPerRow)
    let times = try fixture("photo/times")
    let calibrations = try [CV.createCalibrateDebevec(), CV.createCalibrateRobertson()] as [CalibrateCRF]
    for calibrate in calibrations {
      let expected = try calibrate.process(frames, times: times)
      // The check for kept arguments passes copies without padding.
      let actual = try Mat.$keptArgumentHandler.withValue(nil) { try calibrate.process(regions, times: times) }
      // Values that don't occur in the images have no response, which is NaN.
      let pairs = try zip(expected.elements(as: Float.self), actual.elements(as: Float.self))
      #expect(pairs.allSatisfy { $0 == $1 || ($0.isNaN && $1.isNaN) })
      #expect(try expected.elements(as: Float.self).contains { $0 > 0 })
    }
  }

  @Test func exposuresNeedPixelsAndThreeChannels() throws {
    let empty = try [Mat](repeating: Mat(rows: 5, cols: 0, channels: 3), count: 2)
    let times = try Mat(rows: 2, cols: 1, elements: [Float(1), 2])
    let logarithmic = try CV.createMergeDebevec()
    expectError(code: Code.assertion, containing: "validExposures") { _ = try logarithmic.process(empty, times: times) }
    expectError(code: Code.assertion, containing: "validExposures") {
      _ = try CV.createCalibrateDebevec(samples: 70, lambda: 10, random: true).process(empty, times: times)
    }
    // Without a response OpenCV changes the first three values of the default one, whatever the channels.
    let gray = try (0..<2).map { try CV.extractChannel(fixture("photo/exposure\($0)"), coi: 0) }
    expectError(code: Code.assertion, containing: "channels() == 3") { _ = try logarithmic.process(gray, times: times) }
    expectError(code: Code.assertion, containing: "channels() == 3") {
      _ = try logarithmic.process(gray, times: times, response: Mat())
    }
    expectError(code: Code.assertion, containing: "channels() == 3") {
      _ = try (logarithmic as MergeExposures).process(gray, times: times, response: Mat())
    }
  }

  @Test func alignmentRequiresBytesAndOneHalving() throws {
    let src = try fixture("photo/input"), gray = try fixture("photo/pivot")
    let align = try CV.createAlignMTB(), times = try Mat(rows: 2, cols: 1, elements: [Float(1), 2])
    let deepGray = try Mat(rows: gray.rows, cols: gray.cols, elements: gray.elements(as: UInt8.self).map(Float.init))
    let deep = try Mat(rows: src.rows, cols: src.cols, channels: 3, elements: src.elements(as: UInt8.self).map(UInt16.init))
    func reject(_ gray: Mat, _ color: Mat) {
      expectError(code: Code.assertion, containing: "validAlignment") { _ = try align.calculateShift(gray, img1: gray) }
      expectError(code: Code.assertion, containing: "validAlignment") { _ = try align.process([color, color]) }
      expectError(code: Code.assertion, containing: "validAlignment") {
        _ = try align.process([color, color], times: times, response: Mat())
      }
      expectError(code: Code.assertion, containing: "validAlignment") {
        _ = try (align as AlignExposures).process([color, color], times: times, response: Mat())
      }
    }
    reject(deepGray, deep)
    try reject(Mat(rows: 1, cols: 1), Mat(rows: 1, cols: 1, channels: 3))
    try align.setMaxBits(0)
    reject(gray, src)
    expectError(code: Code.assertion, containing: "channels() == 1") { _ = try align.computeBitmaps(src) }
  }

  /// OpenCV reads the times as `Float` without checking, so other values gave a wrong picture.
  @Test func mergingRequiresOneFloatPerExposure() throws {
    let frames = try (0..<3).map { try fixture("photo/exposure\($0)") }
    let values: [Float] = [0.25, 0.5, 1]
    let logarithmic = try CV.createMergeDebevec(), linear = try CV.createMergeRobertson()
    let floating = Tolerance(maximum: 1e-6, share: 1)
    let pairs: [Float] = values.flatMap { [$0, 9] }
    let column = try Mat(rows: 3, cols: 2, elements: pairs).region(rows: 0..<3, cols: 0..<1)
    for times in try [Mat(rows: 3, cols: 1, elements: values), Mat(rows: 1, cols: 3, elements: values), column] {
      try expect(logarithmic.process(frames, times: times), matches: "photo/logMerge")
      try expect(linear.process(frames, times: times), matches: "photo/linearMerge", floating)
    }
    let invalid = try [
      Mat(rows: 3, cols: 1, elements: values.map(Double.init)), Mat(rows: 3, cols: 1, elements: [Int32(1), 2, 4]),
      Mat(rows: 3, cols: 1, channels: 2, elements: pairs), Mat(rows: 2, cols: 1, elements: [Float(0.25), 0.5]),
      Mat(rows: 4, cols: 1, elements: values + [2]), Mat()
    ]
    for times in invalid {
      for merge in [logarithmic, linear] as [MergeExposures] {
        #expect(throws: OpenCVError.self) { try merge.process(frames, times: times, response: Mat()) }
      }
      var output = Mat()
      #expect(throws: OpenCVError.self) { try logarithmic.process(frames, times: times) }
      #expect(throws: OpenCVError.self) { try logarithmic.process(frames, times: times, into: &output) }
      #expect(throws: OpenCVError.self) { try logarithmic.process(frames, times: times, response: Mat(), into: &output) }
      #expect(throws: OpenCVError.self) { try linear.process(frames, times: times) }
      #expect(throws: OpenCVError.self) { try linear.process(frames, times: times, into: &output) }
      #expect(throws: OpenCVError.self) { try linear.process(frames, times: times, response: Mat(), into: &output) }
      #expect(throws: OpenCVError.self) { try CV.createCalibrateRobertson().process(frames, times: times) }
      #expect(throws: OpenCVError.self) { try CV.createCalibrateDebevec().process(frames, times: times) }
      #expect(output.isEmpty)
    }
  }
}
