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
    try expect(CV.fastNlMeansDenoising(source, h: [6]), matches: "photo/channelsDefault")
    try expect(CV.fastNlMeansDenoisingColored(source), matches: "photo/coloredDefault")
    try expect(CV.fastNlMeansDenoisingMulti(observations, imgToDenoiseIndex: 1, temporalWindowSize: 3),
               matches: "photo/multiDefault")
    try expect(CV.fastNlMeansDenoisingMulti(frames, imgToDenoiseIndex: 1, temporalWindowSize: 3, h: [6]),
               matches: "photo/multiChannelsDefault")
    try expect(CV.fastNlMeansDenoisingColoredMulti(frames, imgToDenoiseIndex: 1, temporalWindowSize: 3),
               matches: "photo/multiColorDefault")
    var reused = try Mat(rows: source.rows, cols: source.cols, channels: 3)
    try CV.fastNlMeansDenoisingColored(source, into: &reused)
    try expect(reused, matches: "photo/coloredDefault")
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
    try expect(CV.inpaint(source, inpaintMask: holes, inpaintRadius: 2.5, flags: .telea), matches: "photo/inpaintTelea")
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
    for empty in try [Mat(rows: 5, cols: 0, channels: 3), Mat(rows: 0, cols: 5, channels: 3)] {
      expectError(code: Code.assertion, containing: "empty") {
        _ = try CV.correctChromaticAberration(empty, coefficients: model.coeffMat, imageSize: Size(width: empty.cols, height: empty.rows),
                                              calibDegree: model.degree)
      }
    }
    #expect(throws: OpenCVError.self) {
      try CV.correctChromaticAberration(src, coefficients: raw, imageSize: model.calibSize, calibDegree: 1)
    }
  }

  private func image(_ rows: Int, _ cols: Int, _ channels: Int = 3) throws -> Mat {
    try Mat(rows: rows, cols: cols, channels: channels, elements: [UInt8](repeating: 90, count: rows * cols * channels))
  }

  private func floats(_ rows: Int, _ cols: Int, _ channels: Int = 3) throws -> Mat {
    try Mat(rows: rows, cols: cols, channels: channels, elements: [Float](repeating: 0.5, count: rows * cols * channels))
  }

  /// OpenCV writes three bytes per pixel and keeps two gradients per channel without looking at the type.
  @Test func editingRequiresThreeChannelsOfBytes() throws {
    let source = try fixture("photo/input"), mask = try fixture("photo/mask"), point = Point(x: 17, y: 11)
    let background = try fixture("photo/background")
    for invalid in try [1, 2, 4].map({ try image(30, 36, $0) }) + [floats(30, 36)] {
      expectError(code: Code.assertion, containing: "arg_dst") {
        _ = try CV.seamlessClone(source, dst: invalid, mask: mask, p: point, flags: .mixedClone)
      }
    }
    for invalid in try [1, 2, 4].map({ try image(source.rows, source.cols, $0) }) + [floats(source.rows, source.cols)] {
      if invalid.channels != 1 {
        expectError(code: Code.assertion, containing: "arg_src") {
          _ = try CV.seamlessClone(invalid, dst: background, mask: mask, p: point, flags: .normalClone)
        }
      }
      expectError(code: Code.assertion, containing: "CV_8UC3") { _ = try CV.colorChange(invalid, mask: mask) }
      expectError(code: Code.assertion, containing: "CV_8UC3") { _ = try CV.illuminationChange(invalid, mask: mask) }
      expectError(code: Code.assertion, containing: "CV_8UC3") { _ = try CV.textureFlattening(invalid, mask: mask) }
    }
    expectError(code: Code.assertion, containing: "arg_flags") {
      _ = try CV.seamlessClone(source, dst: background, mask: mask, p: point, flags: .other(0))
    }
  }

  @Test func inpaintingNeedsTwoRowsAndColumns() throws {
    for (rows, cols) in [(1, 9), (9, 1)] {
      let line = try image(rows, cols)
      var mask = try Mat(rows: rows, cols: cols)
      for flags in [InpaintMethod.telea, .ns] {
        // Nothing to fill in leaves the image as it is.
        #expect(try CV.inpaint(line, inpaintMask: mask, inpaintRadius: 2, flags: flags).elements(as: UInt8.self)
                == line.elements(as: UInt8.self))
      }
      try mask.setElement(UInt8(1), at: [0, 0])
      for flags in [InpaintMethod.telea, .ns] {
        expectError(code: Code.assertion, containing: "rows > 1") {
          _ = try CV.inpaint(line, inpaintMask: mask, inpaintRadius: 2, flags: flags)
        }
      }
    }
  }

  @Test func liveWireUsesTheCurrentImageBounds() throws {
    let source = try fixture("photo/tiny")
    let scissors = try CV.segmentation.IntelligentScissorsMB()
    try scissors.applyImage(fixture("photo/gray"))
    try scissors.applyImage(source)
    expectError(code: Code.assertion, containing: "bounds.contains") {
      try scissors.buildMap(Point(x: 3, y: 4))
    }
    try scissors.buildMap(Point(x: 2, y: 2))
    try expect(scissors.getContour(Point()), matches: "photo/tinyPath")
  }

  @Test func windowsOnTinyImages() throws {
    let gray = try fixture("photo/tiny")
    let color = try CV.cvtColor(gray, code: .gray2bgr)
    for (template, search) in [(65_535, 3), (3, -3)] {
      expectError(code: Code.assertion, containing: "validWindows") {
        _ = try CV.fastNlMeansDenoising(gray, templateWindowSize: template, searchWindowSize: search)
      }
    }
    try expect(CV.fastNlMeansDenoising(gray, templateWindowSize: 181, searchWindowSize: 3),
               matches: "photo/tinyDenoised")
    try expect(CV.fastNlMeansDenoisingColored(color, templateWindowSize: 127, searchWindowSize: 3),
               matches: "photo/tinyColored")
    try expect(CV.fastNlMeansDenoisingColoredMulti([color], imgToDenoiseIndex: 0, temporalWindowSize: 1,
                                                  templateWindowSize: 127, searchWindowSize: 3),
               matches: "photo/tinyMulti")
  }

  @Test func zeroSpatialScaleDependsOnTheFilter() throws {
    let color = try CV.cvtColor(fixture("photo/tiny"), code: .gray2bgr)
    try expect(CV.edgePreservingFilter(color, flags: .recursive, sigmaS: 0), matches: "photo/tinyRecursive")
    expectError(code: Code.assertion, containing: "arg_sigma_s") {
      _ = try CV.edgePreservingFilter(color, flags: .normalizedConvolution, sigmaS: 0)
    }
    try expect(CV.edgePreservingFilter(color, flags: .normalizedConvolution, sigmaS: 0.1),
               matches: "photo/tinyNormalized")
    let row = try color.region(rows: 0..<1, cols: 0..<3)
    try expect(CV.edgePreservingFilter(row, flags: .normalizedConvolution, sigmaS: 0.1), matches: "photo/tinyRow")
  }

  @Test func denoisingWindowsHaveLimits() throws {
    let source = try fixture("photo/input"), gray = try fixture("photo/gray")
    for window in [-5, -3] {
      for (template, search) in [(3, window), (window, 7)] {
        expectError(code: Code.assertion, containing: "validWindows") {
          _ = try CV.fastNlMeansDenoising(gray, templateWindowSize: template, searchWindowSize: search)
        }
        expectError(code: Code.assertion, containing: "validWindows") {
          _ = try CV.fastNlMeansDenoising(source, h: [3], templateWindowSize: template, searchWindowSize: search)
        }
        expectError(code: Code.assertion, containing: "validWindows") {
          _ = try CV.fastNlMeansDenoisingColored(source, templateWindowSize: template, searchWindowSize: search)
        }
        expectError(code: Code.assertion, containing: "validWindows") {
          _ = try CV.fastNlMeansDenoisingMulti([gray, gray, gray], imgToDenoiseIndex: 1, temporalWindowSize: 3,
                                               templateWindowSize: template, searchWindowSize: search)
        }
        expectError(code: Code.assertion, containing: "validWindows") {
          _ = try CV.fastNlMeansDenoisingMulti([gray, gray, gray], imgToDenoiseIndex: 1, temporalWindowSize: 3, h: [3],
                                               templateWindowSize: template, searchWindowSize: search)
        }
        expectError(code: Code.assertion, containing: "validWindows") {
          _ = try CV.fastNlMeansDenoisingColoredMulti([source, source, source], imgToDenoiseIndex: 1, temporalWindowSize: 3,
                                                      templateWindowSize: template, searchWindowSize: search)
        }
      }
      expectError(code: Code.assertion, containing: "temporalWindowSize > 0") {
        _ = try CV.fastNlMeansDenoisingMulti([gray, gray, gray], imgToDenoiseIndex: 1, temporalWindowSize: window)
      }
    }
    // The largest distance between two windows has to fit in an Int32, which is an index of the weights.
    let board = try Mat(rows: 8, cols: 8, channels: 4, elements: (0..<256).map { (i: Int) -> UInt8 in
      (i / 4 + i / 32) % 2 == 0 ? 0 : 255
    })
    #expect(try CV.fastNlMeansDenoising(board, templateWindowSize: 89, searchWindowSize: 3).rows == 8)
    expectError(code: Code.assertion, containing: "validWindows") {
      _ = try CV.fastNlMeansDenoising(board, templateWindowSize: 91, searchWindowSize: 3)
    }
    expectError(code: Code.assertion, containing: "validWindows") {
      _ = try CV.fastNlMeansDenoisingMulti([board, board, board], imgToDenoiseIndex: 1, temporalWindowSize: 3,
                                           templateWindowSize: 95, searchWindowSize: 3)
    }
  }

  @Test func totalVariationRequiresBytes() throws {
    let gray = try fixture("photo/gray")
    for invalid in try [floats(gray.rows, gray.cols, 1), image(gray.rows, gray.cols)] {
      expectError(code: Code.assertion, containing: "CV_8U") { _ = try CV.denoise_TVL1([invalid, invalid]) }
      expectError(code: Code.assertion, containing: "CV_8U") { _ = try CV.denoise_TVL1([gray, invalid]) }
    }
    expectError(code: Code.assertion, containing: "CV_8U") { _ = try CV.denoise_TVL1([Mat(rows: 5, cols: 0)]) }
  }

  @Test func edgeAwareFiltersCheckImagesAndScales() throws {
    let source = try fixture("photo/input")
    for flags in [EdgePreservingFilter.recursive, .normalizedConvolution] {
      for invalid in try [image(40, 40, 4), Mat(rows: 5, cols: 0, channels: 3), Mat(rows: 0, cols: 5, channels: 3)] {
        expectError(code: Code.assertion, containing: "arg_src") { _ = try CV.edgePreservingFilter(invalid, flags: flags) }
      }
      for (s, r) in [(60, 0), (60, -0.4), (-60, 0.4), (Float.nan, 0.4)] as [(Float, Float)] {
        expectError(code: Code.assertion, containing: "sigma") {
          _ = try CV.edgePreservingFilter(source, flags: flags, sigmaS: s, sigmaR: r)
        }
      }
    }
    expectError(code: Code.assertion, containing: "arg_src") {
      _ = try CV.edgePreservingFilter(image(40, 40, 1), flags: .normalizedConvolution)
    }
    expectError(code: Code.assertion, containing: "arg_flags") { _ = try CV.edgePreservingFilter(source, flags: .other(9)) }
    for invalid in try [Mat(rows: 5, cols: 0, channels: 3), Mat(rows: 0, cols: 5, channels: 3)] {
      expectError(code: Code.assertion, containing: "empty") { _ = try CV.stylization(invalid) }
      expectError(code: Code.assertion, containing: "empty") { _ = try CV.pencilSketch(invalid) }
    }
    for (s, r) in [(60, 0), (60, -0.4), (-60, 0.4), (0, 0.4)] as [(Float, Float)] {
      expectError(code: Code.assertion, containing: "sigma") { _ = try CV.stylization(source, sigmaS: s, sigmaR: r) }
      expectError(code: Code.assertion, containing: "sigma") { _ = try CV.pencilSketch(source, sigmaS: s, sigmaR: r) }
      if s != 0 {
        expectError(code: Code.assertion, containing: "sigma") { _ = try CV.detailEnhance(source, sigmaS: s, sigmaR: r) }
      }
    }
    // The normalized convolution reads outside of its sums if no pixel of a row is as far as its radius.
    let flat = try image(50, 50)
    expectError(code: Code.assertion, containing: "fitsConvolution") {
      _ = try CV.edgePreservingFilter(flat, flags: .normalizedConvolution)
    }
    expectError(code: Code.assertion, containing: "fitsConvolution") { _ = try CV.stylization(flat) }
    try expect(CV.edgePreservingFilter(flat, flags: .normalizedConvolution, sigmaS: 30), matches: "photo/flat")
    try expect(CV.edgePreservingFilter(flat), matches: "photo/flat")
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
