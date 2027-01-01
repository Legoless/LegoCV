import LegoCV
import Testing

extension PaddedInputTests {
  @Test(arguments: [false, true])
  func sparseFlowWithPaddedInitialEstimates(_ useObject: Bool) throws {
    let a = try fixture("video/first"), b = try fixture("video/second")
    let points = try fixture("video/points")
    let size = Size(width: 11, height: 9)
    let stop = TermCriteria(type: [.count, .eps], maxCount: 17, epsilon: 0.005)
    let flags: OpticalFlowFlags = [.useInitialFlow, .lkGetMinEigenvalues]
    // Give the function sole ownership of a view. An alias would cause Swift
    // to make a packed copy before the C++ wrapper receives the matrix.
    var next = try padded(fixture("video/initialPoints"))
    let found: (status: Mat, err: Mat)
    if useObject {
      let tracker = try SparsePyrLKOpticalFlow.create(winSize: size, maxLevel: 1, crit: stop, flags: flags,
                                                     minEigThreshold: 1e-5)
      found = try tracker.calc(a, nextImg: b, prevPts: points, nextPts: &next)
    } else {
      found = try CV.calcOpticalFlowPyrLK(a, nextImg: b, prevPts: points, nextPts: &next, winSize: size,
                                         maxLevel: 1, criteria: stop, flags: flags, minEigThreshold: 1e-5)
    }
    try expect(next, matches: "video/refinedPoints")
    try expect(found.status, matches: "video/refinedStatus")
    // The minimum eigenvalue is computed from summed single-precision gradients.
    try expect(found.err, matches: "video/eigenvalues", Tolerance(maximum: 1e-7, share: 1))
  }

  @Test(arguments: ["affine", "translation", "rigid", "multiscale", "multiscale64"])
  func correlationWithPaddedInitialWarp(_ kind: String) throws {
    let a = try fixture("video/first"), b = try fixture("video/second")
    let first = try fixture("video/firstMask"), second = try fixture("video/secondMask")
    let scores = try fixture("Generated/video/correlation").elements(as: Double.self)
    let stop = TermCriteria(type: [.count, .eps], maxCount: 15, epsilon: 1e-5)
    var warp = try padded(fixture("video/seed"))
    let reference: Double, score: Double
    switch kind {
    case "affine":
      warp = try padded(Mat(rows: 2, cols: 3, elements: [Float(1), 0, 0, 0, 1, 0]))
      score = try CV.findTransformECC(a, inputImage: b, warpMatrix: &warp)
      reference = scores[1]
    case "translation":
      score = try CV.findTransformECC(a, inputImage: b, warpMatrix: &warp, motionType: .translation,
                                      criteria: stop, inputMask: second, gaussFiltSize: 3)
      reference = scores[2]
    case "rigid":
      score = try CV.findTransformECCWithMask(a, inputImage: b, templateMask: first, inputMask: second,
                                              warpMatrix: &warp, motionType: .euclidean, criteria: stop)
      reference = scores[3]
    default:
      if kind == "multiscale64" {
        warp = try padded(Mat(rows: 2, cols: 3, elements: doubles(fixture("video/seed"))))
      }
      var params = try ECCParameters()
      params.motionType = .translation
      params.nlevels = 2
      params.criteria = stop
      params.itersPerLevel = [12, 8]
      params.gaussFiltSize = 3
      score = try CV.findTransformECCMultiScale(a, sample: b, warpMatrix: &warp, eccParams: params,
                                               referenceMask: first, sampleMask: second)
      reference = scores[4]
    }
    // CPU-specific products round the iterative Float warp updates by less
    // than a millionth of a pixel. Scores integrate the resulting interpolation.
    let path = kind == "multiscale64" ? "Generated/layout" : "video"
    try expect(warp, matches: "\(path)/\(kind)", Tolerance(maximum: 1e-6, share: 1))
    #expect(abs(score - reference) <= 2e-7)
  }
}
