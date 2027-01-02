import Foundation
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct VideoFlowTests {
  @Test func emptyECCPyramidThrowsBeforeTheFirstLevelIsAccessed() throws {
    let source = try fixture("photo/gray")
    var params = try ECCParameters()
    params.nLevels = 0
    var warp = Mat()
    #expect(throws: OpenCVError.self) {
      try CV.findTransformECCMultiScale(source, sample: source, warpMatrix: &warp, eccParams: params)
    }
  }

  @Test func invalidFlowAndBackgroundSizesFailAtTheSetter() throws {
    // OpenCV uses these as divisors, strides or allocation sizes in its next update.
    let dis = try DISOpticalFlow.create()
    #expect(throws: OpenCVError.self) { try dis.setPatchStride(0) }
    #expect(throws: OpenCVError.self) { try dis.setPatchSize(0) }
    #expect(throws: OpenCVError.self) { try dis.setFinestScale(-1) }
    #expect(throws: OpenCVError.self) { try dis.setCoarsestScale(-2) }
    #expect(throws: OpenCVError.self) { try CV.createBackgroundSubtractorKNN().setNSamples(0) }
    #expect(throws: OpenCVError.self) { try CV.createBackgroundSubtractorMOG2().setNMixtures(0) }
  }

  @Test func sparseFlowPyramidStatusAndErrors() throws {
    let a = try fixture("video/first"), b = try fixture("video/second")
    let pyramid = try CV.buildOpticalFlowPyramid(a, winSize: Size(width: 9, height: 7), maxLevel: 2,
                                                 pyrBorder: .replicate, derivBorder: .constant, tryReuseInputImage: false)
    try expectNumbers([Double(pyramid.result), Double(pyramid.pyramid.count)], "video/pyramid")
    for (i, layer) in pyramid.pyramid.enumerated() { try expect(layer, matches: "video/level\(i)") }
    let points = try fixture("video/points")
    var next = Mat()
    let found = try CV.calcOpticalFlowPyrLK(a, nextImg: b, prevPts: points, nextPts: &next)
    // Five successful tracks, so every residual is defined. The interpolated
    // Float coordinates on x86 and ARM differ by one ulp near pixel 30.
    try expect(next, matches: "video/locations", Tolerance(maximum: 4e-6, share: 1))
    try expect(found.status, matches: "video/status")
    try expect(found.err, matches: "video/error")
    let tracker = try SparsePyrLKOpticalFlow.create()
    func settings() throws -> [Double] {
      let win = try tracker.getWinSize(), criteria = try tracker.getTermCriteria()
      return try [Double(win.width), Double(win.height), Double(tracker.getMaxLevel()), Double(criteria.type.rawValue),
                  Double(criteria.maxCount), criteria.epsilon, Double(tracker.getFlags().rawValue), tracker.getMinEigThreshold()]
    }
    try expectNumbers(settings(), "video/sparseDefaults")
    try tracker.setWinSize(Size(width: 11, height: 9))
    try tracker.setMaxLevel(1)
    try tracker.setTermCriteria(TermCriteria(type: [.count, .eps], maxCount: 17, epsilon: 0.005))
    try tracker.setFlags([.useInitialFlow, .lkGetMinEigenvalues])
    try tracker.setMinEigThreshold(1e-5)
    try expectNumbers(settings(), "video/sparseSettings")
    let initial = try fixture("video/initialPoints")
    next = initial
    let refined = try tracker.calc(a, nextImg: b, prevPts: points, nextPts: &next)
    try expect(initial, matches: "video/initialPoints")
    try expect(next, matches: "video/refinedPoints")
    try expect(refined.status, matches: "video/refinedStatus")
    // The minimum eigenvalue is computed from summed single-precision gradients.
    try expect(refined.err, matches: "video/eigenvalues", Tolerance(maximum: 1e-7, share: 1))
    var missing = Mat()
    #expect(throws: OpenCVError.self) { try tracker.calc(a, nextImg: b, prevPts: points, nextPts: &missing) }
    #expect(throws: OpenCVError.self) { try CV.buildOpticalFlowPyramid(a, winSize: Size(), maxLevel: 1) }
  }

  @Test func farnebackWithInitialEstimatesAndGaussianWindow() throws {
    let a = try fixture("video/first"), b = try fixture("video/second")
    let initial = try fixture("video/initialFlow")
    var flow = initial
    try CV.calcOpticalFlowFarneback(a, next: b, flow: &flow, pyrScale: 0.65, levels: 2, winSize: 9,
                                    iterations: 3, polyN: 5, polySigma: 1.1, flags: .useInitialFlow)
    // Polynomial expansion and repeated Float interpolation use different SIMD
    // reductions. The maximum measured difference was 2.7e-6 pixels.
    let floating = Tolerance(maximum: 4e-6, share: 1)
    try expect(flow, matches: "video/farneback", floating)
    try expect(initial, matches: "video/initialFlow")
    let fb = try FarnebackOpticalFlow.create()
    func settings() throws -> [Double] {
      try [Double(fb.getNumLevels()), fb.getPyrScale(), fb.getFastPyramids() ? 1 : 0, Double(fb.getWinSize()),
           Double(fb.getNumIters()), Double(fb.getPolyN()), fb.getPolySigma(), Double(fb.getFlags().rawValue)]
    }
    try expectNumbers(settings(), "video/farnebackDefaults")
    try fb.setNumLevels(2)
    try fb.setPyrScale(0.5)
    try fb.setFastPyramids(true)
    try fb.setWinSize(11)
    try fb.setNumIters(4)
    try fb.setPolyN(7)
    try fb.setPolySigma(1.5)
    try fb.setFlags(.farnebackGaussian)
    try expectNumbers(settings(), "video/farnebackSettings")
    try fb.calc(a, I1: b, flow: &flow)
    try fb.collectGarbage()
    try expect(flow, matches: "video/gaussianFlow", floating)
    var invalid = a
    #expect(throws: OpenCVError.self) {
      try CV.calcOpticalFlowFarneback(a, next: b, flow: &invalid, pyrScale: 0.5, levels: 2, winSize: 9,
                                      iterations: 3, polyN: 5, polySigma: 1.1, flags: .useInitialFlow)
    }
  }

  @Test func separateAndInterleavedVariationalFlow() throws {
    let a = try fixture("video/first"), b = try fixture("video/second")
    let refine = try VariationalRefinement.create()
    func settings() throws -> [Double] {
      try [Double(refine.getFixedPointIterations()), Double(refine.getSorIterations()), Double(refine.getOmega()),
           Double(refine.getAlpha()), Double(refine.getDelta()), Double(refine.getGamma()), Double(refine.getEpsilon())]
    }
    try expectNumbers(settings(), "video/variationDefaults")
    try refine.setFixedPointIterations(2)
    try refine.setSorIterations(3)
    try refine.setOmega(1.25)
    try refine.setAlpha(15)
    try refine.setDelta(3)
    try refine.setGamma(7)
    try refine.setEpsilon(0.04)
    try expectNumbers(settings(), "video/variationSettings")
    let initial = try fixture("video/initialFlow")
    var flow = initial
    try refine.calc(a, I1: b, flow: &flow)
    let parts = try CV.split(initial)
    var u = parts[0], v = parts[1]
    try refine.calcUV(a, I1: b, flowU: &u, flowV: &v)
    try refine.collectGarbage()
    // Single-precision successive over-relaxation rounds a few values by an ulp.
    let floating = Tolerance(maximum: 2e-7, share: 1)
    try expect(flow, matches: "video/variation", floating)
    try expect(u, matches: "video/horizontal", floating)
    try expect(v, matches: "video/vertical", floating)
    try expect(CV.merge(parts), matches: "video/initialFlow")
    var invalid = Mat()
    #expect(throws: OpenCVError.self) { try refine.calcUV(a, I1: b, flowU: &u, flowV: &invalid) }
  }

  @Test func denseInverseSearch() throws {
    let dis = try DISOpticalFlow.create(preset: .medium)
    func settings() throws -> [Double] {
      let pyramid = try [dis.getFinestScale(), dis.getCoarsestScale(), dis.getPatchSize(), dis.getPatchStride(),
                         dis.getGradientDescentIterations(), dis.getVariationalRefinementIterations()]
      let refine = try [dis.getVariationalRefinementAlpha(), dis.getVariationalRefinementDelta(),
                        dis.getVariationalRefinementGamma(), dis.getVariationalRefinementEpsilon()]
      let flags: [Double] = try [dis.getUseMeanNormalization() ? 1 : 0, dis.getUseSpatialPropagation() ? 1 : 0]
      return pyramid.map(Double.init) + refine.map(Double.init) + flags
    }
    try expectNumbers(settings(), "video/disDefaults")
    try dis.setFinestScale(0)
    try dis.setCoarsestScale(0)
    try dis.setPatchSize(6)
    try dis.setPatchStride(2)
    try dis.setGradientDescentIterations(8)
    try dis.setVariationalRefinementIterations(2)
    try dis.setVariationalRefinementAlpha(14)
    try dis.setVariationalRefinementDelta(3)
    try dis.setVariationalRefinementGamma(8)
    try dis.setVariationalRefinementEpsilon(0.02)
    try dis.setUseMeanNormalization(false)
    try dis.setUseSpatialPropagation(false)
    try expectNumbers(settings(), "video/disSettings")
    let a = try fixture("video/first"), b = try fixture("video/second")
    var flow = Mat()
    try dis.calc(a, I1: b, flow: &flow)
    // Clearing DIS would also discard its refinement processors. A refused cleanup leaves it usable.
    #expect(throws: OpenCVError.self) { try dis.collectGarbage() }
    // Float gradients and refinement accumulate rounding at patch boundaries.
    try expect(flow, matches: "video/dis", Tolerance(maximum: 3e-6, share: 1))
    #expect(throws: OpenCVError.self) { try dis.calc(a, I1: fixture("photo/gray"), flow: &flow) }
  }

  @Test func correlationAndAllWarpEstimates() throws {
    let a = try fixture("video/first"), b = try fixture("video/second")
    let first = try fixture("video/firstMask"), second = try fixture("video/secondMask")
    var scores = try [CV.computeECC(a, inputImage: b, inputMask: first)]
    var warp = Mat()
    scores.append(try CV.findTransformECC(a, inputImage: b, warpMatrix: &warp))
    // The iterative least-squares updates are stored in Float. CPU-specific
    // matrix products move a translation by less than a millionth of a pixel.
    let floating = Tolerance(maximum: 1e-6, share: 1)
    try expect(warp, matches: "video/affine", floating)
    let stop = TermCriteria(type: [.count, .eps], maxCount: 15, epsilon: 1e-5)
    let seed = try fixture("video/seed")
    warp = seed
    scores.append(try CV.findTransformECC(a, inputImage: b, warpMatrix: &warp, motionType: .translation,
                                          criteria: stop, inputMask: second, gaussFiltSize: 3))
    try expect(warp, matches: "video/translation", floating)
    warp = seed
    scores.append(try CV.findTransformECCWithMask(a, inputImage: b, templateMask: first, inputMask: second,
                                                  warpMatrix: &warp, motionType: .euclidean, criteria: stop))
    try expect(warp, matches: "video/rigid", floating)
    var params = try ECCParameters()
    try expectNumbers([Double(params.motionType.rawValue), Double(params.criteria.type.rawValue),
                       Double(params.criteria.maxCount), params.criteria.epsilon, Double(params.itersPerLevel.count),
                       Double(params.gaussFiltSize), Double(params.nLevels), Double(params.interpolation.rawValue)],
                      "video/eccDefaults")
    params.motionType = .translation
    params.nLevels = 2
    params.criteria = stop
    params.itersPerLevel = [12, 8]
    params.gaussFiltSize = 3
    warp = seed
    scores.append(try CV.findTransformECCMultiScale(a, sample: b, warpMatrix: &warp, eccParams: params,
                                                    referenceMask: first, sampleMask: second))
    try expect(warp, matches: "video/multiscale", floating)
    try expect(seed, matches: "video/seed")
    // Scores integrate the same rounded, interpolated pixels.
    try expectNumbers(scores, "video/correlation", tolerance: 2e-7)
    try expectMediaEnums([MotionType.euclidean, DISOpticalFlow.Preset.medium], "video/flowOptions")
    var invalid = a
    #expect(throws: OpenCVError.self) { try CV.findTransformECC(a, inputImage: b, warpMatrix: &invalid) }
    #expect(throws: OpenCVError.self) { try CV.computeECC(a, inputImage: seed) }
  }

  @Test func correlationWithEitherMaskOrNeither() throws {
    let a = try fixture("video/first"), b = try fixture("video/second")
    let first = try fixture("video/firstMask"), second = try fixture("video/secondMask")
    let stop = TermCriteria(type: [.count, .eps], maxCount: 15, epsilon: 1e-5)
    let seed = try fixture("video/seed")
    var warp = seed
    var scores = try [CV.computeECC(a, inputImage: b, inputMask: nil)]
    // Rounding in the iterative Float updates moves these translations by less than 1e-6 pixels.
    let rounding = Tolerance(maximum: 1e-6, share: 1)
    scores.append(try CV.findTransformECC(a, inputImage: b, warpMatrix: &warp, motionType: .translation,
                                          criteria: stop, gaussFiltSize: 3))
    try expect(warp, matches: "video/unmasked", rounding)
    warp = seed
    scores.append(try CV.findTransformECCWithMask(a, inputImage: b, templateMask: first, inputMask: nil,
                                                  warpMatrix: &warp, motionType: .euclidean, criteria: stop))
    try expect(warp, matches: "video/templateOnly", rounding)
    warp = seed
    scores.append(try CV.findTransformECCWithMask(a, inputImage: b, inputMask: second,
                                                  warpMatrix: &warp, motionType: .euclidean, criteria: stop))
    // With only the input mask, native Float updates differ by nine ulps near
    // one pixel on Linux arm64. Allow ten. Swapping the mask arguments changes
    // the translation by 3.96e-4 pixels.
    try expect(warp, matches: "video/inputOnly", Tolerance(maximum: 10 * Double(Float.ulpOfOne), share: 1))
    var params = try ECCParameters()
    params.motionType = .translation
    params.nLevels = 2
    params.criteria = stop
    params.itersPerLevel = [12, 8]
    params.gaussFiltSize = 3
    warp = seed
    scores.append(try CV.findTransformECCMultiScale(a, sample: b, warpMatrix: &warp, eccParams: params))
    try expect(warp, matches: "video/unmaskedPyramid", rounding)
    // The scores integrate the same rounded interpolated pixels.
    try expectNumbers(scores, "video/optionalMasks", tolerance: 2e-7)
  }

  @Test func opticalFlowFileAndTruncatedInput() throws {
    try withMediaDirectory { directory throws in
      let file = directory.appendingPathComponent("field.flo")
      #expect(try CV.readOpticalFlow(file.path).isEmpty)
      #expect(try !CV.writeOpticalFlow(file.path, flow: fixture("video/first")))
      let field = try Mat(rows: 2, cols: 3, channels: 2,
                          elements: [Float(-1), 2, 0, 7, 4, 2.5, 1, -3, 8, 2, 1.5, 0.25])
      try #require(try CV.writeOpticalFlow(file.path, flow: field))
      let bytes = try Data(contentsOf: file)
      #expect(try Array(bytes) == fixture("video/floBytes").elements(as: UInt8.self))
      try expect(CV.readOpticalFlow(file.path), matches: "video/fileFlow")
      try bytes.dropLast(4).write(to: file)
      #expect(try CV.readOpticalFlow(file.path).isEmpty)
    }
  }

  @Test func untrackedPointsHaveZeroResidualsOnReusedStorage() throws {
    let image = try Mat(rows: 40, cols: 48, elements: [UInt8](repeating: 91, count: 40 * 48))
    let points = try fixture("video/points")
    var next = Mat(), status = Mat()
    var errors = try fixture("video/error")
    try #require(try errors.elements(as: Float.self).contains { $0 != 0 })
    try CV.calcOpticalFlowPyrLK(image, nextImg: image, prevPts: points, nextPts: &next, into: &status, err: &errors)
    try expect(next, matches: "video/lostLocations")
    try expect(status, matches: "video/lostStatus")
    try expect(errors, matches: "video/lostError")
    let tracker = try SparsePyrLKOpticalFlow.create()
    errors = try fixture("video/error")
    try tracker.calc(image, nextImg: image, prevPts: points, nextPts: &next, into: &status, err: &errors)
    try expect(next, matches: "video/lostLocations")
    try expect(status, matches: "video/lostStatus")
    try expect(errors, matches: "video/lostError")
  }
}
