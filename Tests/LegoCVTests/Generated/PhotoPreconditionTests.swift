import Testing
@testable import LegoCV

extension PreconditionTests {
  @Test func colorEditingNeedsThreeByteChannels() throws {
    let src = try fixture("Generated/photoSource")
    let center = Point(x: src.cols / 2, y: src.rows / 2)
    let gray = try ones(src.rows, src.cols)
    let rgba = try Mat(rows: src.rows, cols: src.cols, channels: 4)
    let wide = try Mat(rows: src.rows, cols: src.cols, depth: .uint16, channels: 3)
    for wrong in [gray, rgba, wide] {
      rejected { _ = try CV.colorChange(wrong) }
      rejected { _ = try CV.illuminationChange(wrong) }
      rejected { _ = try CV.textureFlattening(wrong) }
      rejected { _ = try CV.seamlessClone(src, dst: wrong, p: center, flags: .normalClone) }
      rejected { _ = try CV.stylization(wrong, sigmaS: 5) }
      rejected { _ = try CV.pencilSketch(wrong, sigmaS: 5) }
    }
    for wrong in [rgba, wide] {
      rejected { _ = try CV.seamlessClone(wrong, dst: src, p: center, flags: .normalClone) }
    }
    // The Poisson solvers can round the final byte differently across FFT implementations.
    try expect(CV.colorChange(src, redMul: 1.3), matches: "Generated/photoColor", .rounding)
    try expect(CV.illuminationChange(src), matches: "Generated/photoLight", .rounding)
    try expect(CV.textureFlattening(src), matches: "Generated/photoTexture", .rounding)
    try expect(CV.seamlessClone(src, dst: src, p: center, flags: .normalClone), matches: "Generated/photoClone", .rounding)
    // Normal cloning computes three gradients from a grayscale source.
    try expect(CV.seamlessClone(gray, dst: src, p: center, flags: .normalClone), matches: "Generated/photoGrayClone", .rounding)
    let sketch = try CV.pencilSketch(src, sigmaS: 5)
    #expect(sketch.dst1.channels == 1 && sketch.dst2.channels == 3)
  }

  @Test func normalizedConvolutionNeedsAFiniteWindowInEachDirection() throws {
    let src = try fixture("Generated/photoSource")
    let gray = try ones(src.rows, src.cols)
    let rgba = try Mat(rows: src.rows, cols: src.cols, channels: 4)
    let wide = try Mat(rows: src.rows, cols: src.cols, channels: 3, elements: src.elements(as: UInt8.self).map(UInt16.init))
    rejected { _ = try CV.edgePreservingFilter(rgba) }
    // The recursive filter converts to Float first and rounds to bytes on output.
    try expect(CV.edgePreservingFilter(wide), matches: "Generated/photoWideEdge", .rounding)
    rejected { _ = try CV.edgePreservingFilter(gray, flags: .normalizedConvolution, sigmaS: 5) }
    #expect(try CV.edgePreservingFilter(gray).channels == 1)
    for image in [try Mat(rows: 64, cols: 96, channels: 3), try Mat(rows: 96, cols: 64, channels: 3)] {
      rejected { _ = try CV.edgePreservingFilter(image, flags: .normalizedConvolution) }
      rejected { _ = try CV.stylization(image) }
      #expect(try CV.stylization(image, sigmaS: 10).shape == image.shape)
      #expect(try CV.edgePreservingFilter(image, flags: .normalizedConvolution, sigmaS: 10).shape == image.shape)
    }
    rejected { _ = try CV.stylization(src, sigmaR: 0) }
    rejected { _ = try CV.edgePreservingFilter(src, flags: .normalizedConvolution, sigmaR: 0) }
    // Contrast can make even a short line long enough in the filter's transformed coordinates.
    let checker = (0..<256).flatMap { i in [UInt8](repeating: (i / 16 + i % 16) % 2 == 0 ? 0 : 255, count: 3) }
    let small = try Mat(rows: 16, cols: 16, channels: 3, elements: checker)
    #expect(try CV.stylization(small).shape == small.shape)
    #expect(try CV.edgePreservingFilter(small, flags: .normalizedConvolution).shape == small.shape)
    // Vectorized floating-point filtering may round a final channel by one byte.
    try expect(CV.stylization(src, sigmaS: 5), matches: "Generated/photoStyle", .rounding)
    try expect(CV.edgePreservingFilter(src, flags: .normalizedConvolution, sigmaS: 5), matches: "Generated/photoEdge", .rounding)
  }

  @Test func alignersRequireAtLeastTwoPixelsForAShift() throws {
    let single = try ones(1, 1)
    let tiny = try Mat(rows: 1, cols: 1, channels: 3)
    let gray = try ones(2, 2)
    let rgb = try Mat(rows: 2, cols: 2, channels: 3)
    let align = try CV.createAlignMTB(maxBits: 1, cut: false)
    rejected { _ = try align.calculateShift(single, img1: single) }
    rejected { _ = try align.process([tiny, tiny]) }
    rejected { _ = try align.process([tiny, tiny], times: Mat(), response: Mat()) }
    _ = try align.calculateShift(gray, img1: gray)
    #expect(try align.process([rgb, rgb]).count == 2)
    #expect(try align.process([rgb, rgb], times: Mat(), response: Mat()).count == 2)
  }

  @Test func exposureTimesAreSingleChannelFloats() throws {
    let frames = try (0..<3).map { try fixture("Generated/guardExposure\($0)") }
    let gray = try frames.map { try CV.extractChannel($0, coi: 0) }
    let times = try Mat(rows: 3, cols: 1, elements: [Float(0.25), 0.5, 1])
    let wrong = try Mat(rows: 3, cols: 1, elements: [Double(0.25), 0.5, 1])
    let calibration = try CV.createCalibrateRobertson(maxIter: 3)
    rejected { _ = try calibration.process(gray, times: times) }
    rejected { _ = try calibration.process(frames, times: wrong) }
    let curve = try calibration.process(frames, times: times)
    // Single-precision log, exponent and reduction implementations differ across platforms.
    let tolerance = Tolerance(maximum: 1e-5, share: 1)
    try expect(curve, matches: "Generated/guardResponse", tolerance)
    let logarithmic = try CV.createMergeDebevec()
    let linear = try CV.createMergeRobertson()
    rejected { _ = try logarithmic.process(frames, times: wrong) }
    rejected { _ = try linear.process(frames, times: wrong) }
    rejected { _ = try logarithmic.process(frames, times: wrong, response: Mat()) }
    rejected { _ = try linear.process(frames, times: wrong, response: curve) }
    try expect(logarithmic.process(frames, times: times), matches: "Generated/guardDebevec", tolerance)
    try expect(logarithmic.process(frames, times: times, response: Mat()), matches: "Generated/guardDebevec", tolerance)
    try expect(linear.process(frames, times: times), matches: "Generated/guardRobertson", tolerance)
    try expect(linear.process(frames, times: times, response: curve), matches: "Generated/guardRadiance", tolerance)
  }

  @Test func colorCorrectionChecksPlanesAndReferenceSpaces() throws {
    let image = try fixture("Generated/photoSource")
    let size = Size(width: image.cols, height: image.rows)
    let coefficients = try Mat(rows: 4, cols: 10, depth: .float32)
    let two = try Mat(rows: image.rows, cols: image.cols, channels: 2)
    rejected { _ = try CV.correctChromaticAberration(two, coefficients: coefficients, imageSize: size, calibDegree: 3) }
    let corrected = try CV.correctChromaticAberration(image, coefficients: coefficients, imageSize: size, calibDegree: 3)
    #expect(corrected.shape == image.shape && corrected.channels == 3)

    let patches = try Mat(rows: 24, cols: 1, channels: 3, elements: (1...72).map { Double($0) / 80 })
    let mask = try ones(24, 1)
    rejected { _ = try CV.ccm.ColorCorrectionModel(src: patches, colors: patches, refColorSpace: .other(60)) }
    rejected { _ = try CV.ccm.ColorCorrectionModel(src: patches, colors: patches, refColorSpace: .other(-1),
                                                   coloredPatchesMask: mask) }
    _ = try CV.ccm.ColorCorrectionModel(src: patches, colors: patches, refColorSpace: .srgb)
    _ = try CV.ccm.ColorCorrectionModel(src: patches, colors: patches, refColorSpace: .srgb, coloredPatchesMask: mask)
  }
}
