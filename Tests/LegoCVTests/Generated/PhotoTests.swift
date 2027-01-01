import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct PhotoTests {
  @Test func denoisingStrengthsWindowsAndNorms() throws {
    let source = try fixture("photo/input")
    let gray = try fixture("photo/gray")
    let strengths: [Float] = [2, 8, 5]
    try expect(CV.fastNlMeansDenoising(gray), matches: "photo/denoise")
    try expect(CV.fastNlMeansDenoising(source, h: strengths, templateWindowSize: 3, searchWindowSize: 5,
                                       normType: .l1), matches: "photo/channels")
    try expect(CV.fastNlMeansDenoisingColored(source, h: 4, hColor: 9, templateWindowSize: 3, searchWindowSize: 7),
               matches: "photo/colored")
    let frames = try [fixture("photo/color0"), source, fixture("photo/color2")]
    let observations = try [fixture("photo/mono0"), gray, fixture("photo/mono2")]
    try expect(CV.fastNlMeansDenoisingMulti(observations, imgToDenoiseIndex: 1, temporalWindowSize: 3,
                                            h: 5, templateWindowSize: 3, searchWindowSize: 7), matches: "photo/multi")
    try expect(CV.fastNlMeansDenoisingMulti(frames, imgToDenoiseIndex: 1, temporalWindowSize: 3, h: strengths,
                                            templateWindowSize: 3, searchWindowSize: 5, normType: .l1),
               matches: "photo/multiChannels")
    try expect(CV.fastNlMeansDenoisingColoredMulti(frames, imgToDenoiseIndex: 1, temporalWindowSize: 3,
                                                   h: 6, hColor: 10, templateWindowSize: 3, searchWindowSize: 7),
               matches: "photo/multiColor")
    try expect(CV.denoise_TVL1(observations, lambda: 0.75, iterations: 8), matches: "photo/tvl1")
    #expect(throws: OpenCVError.self) { try CV.fastNlMeansDenoising(source, h: [1, 2]) }
    #expect(throws: OpenCVError.self) {
      try CV.fastNlMeansDenoisingMulti(frames, imgToDenoiseIndex: 0, temporalWindowSize: 3)
    }
    #expect(throws: OpenCVError.self) { try CV.denoise_TVL1([gray, Mat()]) }
  }

  @Test func editingDoesNotModifyASharedMask() throws {
    let source = try fixture("photo/input")
    let background = try fixture("photo/background")
    let mask = try fixture("photo/mask")
    let shared = mask
    try expect(CV.seamlessClone(source, dst: background, mask: mask, p: Point(x: 17, y: 11), flags: .mixedClone),
               matches: "photo/clone")
    try expect(shared, matches: "photo/mask")
    try expect(CV.colorChange(source, mask: mask, redMul: 1.4, greenMul: 0.8, blueMul: 1.2), matches: "photo/change")
    try expect(shared, matches: "photo/mask")
    try expect(CV.illuminationChange(source, mask: mask, alpha: 0.4, beta: 0.6), matches: "photo/illumination")
    try expect(shared, matches: "photo/mask")
    try expect(CV.textureFlattening(source, mask: mask, lowThreshold: 15, highThreshold: 41, kernelSize: 5),
               matches: "photo/texture")
    try expect(shared, matches: "photo/mask")
    try expect(source, matches: "photo/input")
    try expect(background, matches: "photo/background")
    let holes = try fixture("photo/holes")
    try expect(CV.inpaint(source, inpaintMask: holes, inpaintRadius: 2.5, flags: .ns), matches: "photo/inpaint")
    #expect(throws: OpenCVError.self) { try CV.inpaint(source, inpaintMask: background, inpaintRadius: 1, flags: .ns) }
    #expect(throws: OpenCVError.self) {
      try CV.seamlessClone(source, dst: background, mask: mask, p: Point(), flags: .normalClone)
    }
  }

  @Test func editingWithoutAMaskMatchesNoArray() throws {
    let source = try fixture("photo/input"), background = try fixture("photo/background")
    try expect(CV.seamlessClone(source, dst: background, p: Point(x: 17, y: 11), flags: .mixedClone),
               matches: "photo/cloneAll")
    try expect(CV.colorChange(source, mask: nil, redMul: 1.4, greenMul: 0.8, blueMul: 1.2), matches: "photo/changeAll")
    var output = source
    try CV.illuminationChange(source, alpha: 0.4, beta: 0.6, into: &output)
    try expect(output, matches: "photo/illuminationAll")
    try CV.textureFlattening(source, mask: nil, lowThreshold: 15, highThreshold: 41, kernelSize: 5, into: &output)
    try expect(output, matches: "photo/textureAll")
    try expect(source, matches: "photo/input")
    try expect(background, matches: "photo/background")
  }

  @Test func colorAndRenderingOutputs() throws {
    let source = try fixture("photo/input")
    let decolored = try CV.decolor(source)
    try expect(decolored.grayscale, matches: "photo/decolor")
    try expect(decolored.colorBoost, matches: "photo/boost")
    try expect(CV.ccm.gammaCorrection(source, gamma: 1.5), matches: "photo/gamma")
    try expect(CV.edgePreservingFilter(source), matches: "photo/recursive")
    try expect(CV.edgePreservingFilter(source, flags: .normalizedConvolution, sigmaS: 17, sigmaR: 0.32), matches: "photo/edge")
    try expect(CV.detailEnhance(source), matches: "photo/detail")
    let sketch = try CV.pencilSketch(source, sigmaS: 11, sigmaR: 0.12, shadeFactor: 0.04)
    try expect(sketch.dst1, matches: "photo/sketch")
    try expect(sketch.dst2, matches: "photo/sketchColor")
    try expect(CV.stylization(source, sigmaS: 14, sigmaR: 0.27), matches: "photo/style")
    #expect(throws: OpenCVError.self) { try CV.ccm.gammaCorrection(source, gamma: 0) }
    #expect(throws: OpenCVError.self) { try CV.stylization(fixture("photo/gray")) }
    #expect(throws: OpenCVError.self) { try CV.pencilSketch(fixture("photo/gray")) }
  }

  @Test func liveWireUsesEveryCostAndReturnsBothDirections() throws {
    let src = try fixture("photo/input")
    let start = Point(x: 2, y: 4), end = Point(x: 19, y: 16)
    let scissors = try CV.segmentation.IntelligentScissorsMB()
    #expect(throws: OpenCVError.self) { try scissors.getContour(end) }
    let applied = try scissors.setWeights(0.42, weightGradientDirection: 0.25, weightGradientMagnitude: 0.33)
      .setGradientMagnitudeMaxLimit(gradientMagnitudeThresholdMax: 130)
      .setEdgeFeatureZeroCrossingParameters(gradientMagnitudeMinValue: 4).applyImage(src)
    #expect(applied === scissors)
    #expect(throws: OpenCVError.self) { try scissors.buildMap(Point(x: src.cols, y: 1)) }
    try scissors.buildMap(start)
    #expect(throws: OpenCVError.self) { try scissors.getContour(Point(x: -1, y: 0)) }
    try expect(scissors.getContour(end), matches: "photo/zeroCrossing")
    try scissors.setEdgeFeatureCannyParameters(18, 63, apertureSize: 3, l2Gradient: true).applyImage(src)
    try scissors.buildMap(start)
    try expect(scissors.getContour(end, backward: true), matches: "photo/canny")

    var edges = try Mat(rows: 20, cols: 24, elements: [UInt8](repeating: 1, count: 480))
    try CV.line(&edges, pt1: start, pt2: end, color: Scalar(0))
    let directions = try Mat(rows: 20, cols: 24, channels: 2, elements: (0..<960).map { Float($0 % 2) })
    let magnitude = try Mat(rows: 20, cols: 24, elements: [Float](repeating: 0.5, count: 480))
    let custom = try scissors.applyImageFeatures(edges, gradientDirection: directions, gradientMagnitude: magnitude)
    #expect(custom === scissors)
    try CV.setIdentity(&edges)
    #expect(throws: OpenCVError.self) { try scissors.buildMap(Point(x: 0, y: src.rows)) }
    try scissors.buildMap(start)
    try expect(scissors.getContour(end), matches: "photo/contour")
    #expect(throws: OpenCVError.self) {
      try scissors.applyImageFeatures(edges, gradientDirection: src, gradientMagnitude: magnitude)
    }
  }

  @Test func chromaticAberrationWithCalibrationAndBayerData() throws {
    let file = try FileStorage(filename: referenceString("photo/calibration"), flags: [.memory, .read])
    let model = try CV.loadChromaticAberrationParams(file.root())
    try file.release()
    try expect(model.coeffMat, matches: "photo/coefficients")
    try expectNumbers([model.calibSize.width, model.calibSize.height, model.degree].map(Double.init), "photo/model")
    let src = try fixture("photo/input"), raw = try fixture("photo/gray")
    try expect(CV.correctChromaticAberration(src, coefficients: model.coeffMat, imageSize: model.calibSize,
                                             calibDegree: model.degree), matches: "photo/aberration")
    try expect(CV.correctChromaticAberration(raw, coefficients: model.coeffMat, imageSize: model.calibSize,
                                             calibDegree: model.degree, bayerPattern: .bayerBg2bgr), matches: "photo/bayer")
    #expect(throws: OpenCVError.self) {
      try CV.correctChromaticAberration(raw, coefficients: model.coeffMat, imageSize: model.calibSize, calibDegree: 1)
    }
    #expect(throws: OpenCVError.self) {
      try CV.correctChromaticAberration(src, coefficients: model.coeffMat, imageSize: Size(), calibDegree: 1)
    }
    #expect(throws: OpenCVError.self) {
      try CV.correctChromaticAberration(src, coefficients: raw, imageSize: model.calibSize, calibDegree: 1)
    }
  }

  @Test func photoChoicesMatchTheHeaders() throws {
    try expectMediaEnums([
      CV.ccm.CcmType.linear, CV.ccm.InitialMethodType.leastSquares, CV.ccm.ColorCheckerType.macbeth,
      CV.ccm.ColorSpace.linearSrgb, CV.ccm.LinearizationType.gamma, CV.ccm.DistanceType.linearRgb,
      InpaintMethod.ns, LDR.size, SeamlessCloneFlags.mixedClone, EdgePreservingFilter.normalizedConvolution,
      CV.ccm.DistanceType.cmc1To1, CV.ccm.DistanceType.cmc2To1
    ], "photo/options")
  }
}
