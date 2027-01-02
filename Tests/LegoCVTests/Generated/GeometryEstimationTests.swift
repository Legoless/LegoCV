import LegoCV
import Testing

@Suite(.checksKeptArguments) struct GeometryEstimationTests {
  // Consensus samples use single precision. Exact inlier masks are checked separately.
  private let estimate = Tolerance(maximum: 2e-6, share: 1)

  @Test(arguments: CameraRows.allCases)
  func planarFitsRejectOneOutlier(_ rows: CameraRows) throws {
    let source = try rows.geometry("from"), target = try rows.geometry("to")
    var params = try UsacParams()
    let defaults = [params.confidence, params.isParallel ? 1 : 0, Double(params.loIterations),
                    Double(params.loMethod.rawValue), Double(params.loSampleSize), Double(params.maxIterations),
                    Double(params.neighborsSearch.rawValue), Double(params.randomGeneratorState),
                    Double(params.sampler.rawValue), Double(params.score.rawValue), params.threshold,
                    Double(params.finalPolisher.rawValue), Double(params.finalPolisherIterations)]
    try expectNumbers(defaults, "geometry/usacDefaults")
    params.randomGeneratorState = 914
    params.threshold = 0.25
    params.maxIterations = 300
    params.confidence = 0.96
    try CV.setRNGSeed(983)
    let affine = try CV.estimateAffine2D(source, to: target, method: .ransac, ransacReprojThreshold: 0.2,
                                         maxIters: 120, confidence: 0.98, refineIters: 3)
    let robust = try CV.estimateAffine2D(source, target, params: params)
    let partial = try CV.estimateAffinePartial2D(source, to: target)
    try expect(affine.result, matches: "Generated/geometry/fit2D", estimate)
    try expect(affine.inliers, matches: "Generated/geometry/fitMask")
    try expect(robust.result, matches: "Generated/geometry/affineUsac", estimate)
    try expect(robust.inliers, matches: "Generated/geometry/affineUsacMask")
    try expect(partial.result, matches: "Generated/geometry/partial", estimate)
    try expect(partial.inliers, matches: "Generated/geometry/partialMask")
    let shift = try CV.estimateTranslation2D(source, to: rows.geometry("shifted"),
                                             ransacReprojThreshold: 0.4)
    try expectNumbers([shift.result.v0, shift.result.v1], "geometry/offset", tolerance: estimate.maximum)
    try expect(shift.inliers, matches: "Generated/geometry/offsetMask")
    let h = try CV.findHomography(source, dstPoints: target, method: .ransac,
                                  ransacReprojThreshold: 0.25, maxIters: 250, confidence: 0.97)
    let usac = try CV.findHomography(source, dstPoints: target, params: params)
    try expect(h.result, matches: "Generated/geometry/homography", estimate)
    try expect(h.mask, matches: "Generated/geometry/homographyMask")
    try expect(usac.result, matches: "Generated/geometry/homographyUsac", estimate)
    try expect(usac.mask, matches: "Generated/geometry/homographyUsacMask")
  }

  @Test(arguments: CameraRows.allCases)
  func homogeneousCoordinatesAndVisibleSolutions(_ rows: CameraRows) throws {
    let h = try rows.geometry("planarH")
    let parts = try CV.decomposeHomographyMat(h, K: rows.geometry("identity"))
    try expectNumbers([Double(parts.result)], "geometry/decompositions")
    // Normalizing by the middle singular value introduces double-precision SVD rounding.
    try expectViews(parts.rotations, matches: "geometry/homographyR", 1e-10)
    try expectViews(parts.translations, matches: "geometry/homographyT", 1e-10)
    try expectViews(parts.normals, matches: "geometry/homographyN", 1e-10)
    let visible = try CV.filterHomographyDecompByVisibleRefpoints(
      parts.rotations.map(rows.input), normals: parts.normals.map(rows.input),
      beforePoints: rows.geometry("before"),
      afterPoints: rows.geometry("after"), pointsMask: rows.geometry("homographyUsacMask"))
    try expect(visible, matches: "Generated/geometry/visible")
    let homogeneous = try CV.convertPointsToHomogeneous(rows.geometry("from"), dtype: .float64)
    try expect(homogeneous, matches: "Generated/geometry/homogeneous")
    let points = try CV.convertPointsFromHomogeneous(rows.geometry("weighted"))
    try expect(points, matches: "Generated/geometry/cartesian")
  }

  @Test(arguments: CameraRows.allCases)
  func similarityReflectionAndSpatialTranslation(_ rows: CameraRows) throws {
    let source = try rows.geometry("source3D")
    let reflected = try rows.geometry("reflected")
    let similarity = try CV.estimateAffine3DWithScale(source, dst: reflected, forceRotation: false)
    // Umeyama's double-precision SVD permits reflection here and estimates a non-unit scale.
    let svd = Tolerance(maximum: 1e-11, share: 1)
    try expect(similarity.result, matches: "Generated/geometry/similarity", svd)
    let unit = try CV.estimateAffine3DWithoutScale(source, dst: reflected, forceRotation: false)
    try expect(unit, matches: "Generated/geometry/unitScale", svd)
    try expect(CV.estimateAffine3DWithoutScale(source, dst: reflected), matches: "Generated/geometry/properRotation", svd)
    try CV.setRNGSeed(469)
    let affine = try CV.estimateAffine3D(source, dst: reflected, ransacThreshold: 0.3, confidence: 0.95)
    let shift = try CV.estimateTranslation3D(source, dst: rows.geometry("shifted3D"))
    try expect(affine.out, matches: "Generated/geometry/fit3D", estimate)
    try expect(affine.inliers, matches: "Generated/geometry/fit3DMask")
    try expect(shift.out, matches: "Generated/geometry/translation3D", estimate)
    try expect(shift.inliers, matches: "Generated/geometry/translation3DMask")
    try expectNumbers([similarity.scale, affine.result ? 1 : 0, shift.result ? 1 : 0], "geometry/spatial", tolerance: 1e-11)
  }

  @Test func collinearPointsWithDifferentDisplacements() throws {
    let line = try Mat(rows: 6, cols: 3, elements: (0..<6).flatMap { [Float($0), 0, 0] })
    let stretched = try Mat(rows: 6, cols: 3, elements: (0..<6).flatMap { [Float($0 * 2), 0, 0] })
    var fit = Mat(), translation = Mat()
    var mask = try Mat(rows: 6, cols: 1, elements: [UInt8](repeating: 255, count: 6))
    try CV.setRNGSeed(522)
    let affine = try CV.estimateAffine3D(line, dst: stretched, into: &fit, inliers: &mask)
    try expect(mask, matches: "Generated/geometry/noAffineInliers")
    mask = try Mat(rows: 6, cols: 1, elements: [UInt8](repeating: 255, count: 6))
    let shifted = try CV.estimateTranslation3D(line, dst: stretched, ransacThreshold: 0.1,
                                              into: &translation, inliers: &mask)
    try expect(mask, matches: "Generated/geometry/noTranslationInliers")
    try expectNumbers([affine, fit.isEmpty, shifted, translation.isEmpty].map { $0 ? 1 : 0 },
                      "geometry/noSpatialConsensus")
  }

  @Test func insufficientCorrespondences() throws {
    let two = try Mat(rows: 2, cols: 3, depth: .float64)
    let three = try Mat(rows: 3, cols: 2, depth: .float32)
    #expect(throws: OpenCVError.self) { try CV.estimateAffine3DWithScale(two, dst: two) }
    #expect(throws: OpenCVError.self) { try CV.findHomography(three, dstPoints: three) }
    #expect(throws: OpenCVError.self) { try CV.estimateAffine2D(three, to: two) }
  }
}
