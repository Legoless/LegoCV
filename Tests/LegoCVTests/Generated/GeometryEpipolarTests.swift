import LegoCV
import Testing

@Suite(.checksKeptArguments) struct GeometryEpipolarTests {
  private func input(_ name: String) throws -> Mat { try fixture("Generated/geometry/\(name)") }

  @Test func failedConsensusClearsEveryMaskElement() throws {
    let repeated = try Mat(rows: 16, cols: 2, depth: .float32)
    var model = Mat()
    var mask = try Mat(rows: 16, cols: 1, elements: [UInt8](repeating: 255, count: 16))
    try CV.setRNGSeed(613)
    try CV.findFundamentalMat(repeated, repeated, into: &model, mask: &mask)
    try expectNumbers([model.isEmpty ? 1 : 0], "geometry/noFundamental")
    try expect(mask, matches: "Generated/geometry/noFundamentalMask")
    let fresh = try CV.findFundamentalMat(repeated, repeated)
    try expectNumbers([fresh.result.isEmpty ? 1 : 0], "geometry/noFundamental")
    try expect(fresh.mask, matches: "Generated/geometry/noFundamentalMask")
  }

  @Test(arguments: CameraRows.allCases)
  func fundamentalAndEssentialMatrixOverloads(_ rows: CameraRows) throws {
    let a = try rows.geometry("left"), b = try rows.geometry("right"), bad = try rows.geometry("contaminated")
    let first = try rows.geometry("distorted1"), second = try rows.geometry("distorted2")
    let k = try rows.geometry("K1"), d = try rows.geometry("D1"), k2 = try rows.geometry("K2"), d2 = try rows.geometry("D2")
    var params = try UsacParams()
    params.randomGeneratorState = 231
    params.threshold = 0.35
    try CV.setRNGSeed(613)

    func model(_ pair: (result: Mat, mask: Mat), _ name: String) throws {
      // The consensus solvers use float coordinates and return matrices up to scale.
      // Compare all normalized coefficients and every inlier, including the outlier at index 3.
      try expectProjective(pair.result, matches: "geometry/\(name)", tolerance: 2e-6)
      try expect(pair.mask, matches: "Generated/geometry/\(name)Mask")
    }
    try model(CV.findFundamentalMat(a, b, method: .fm8point, ransacReprojThreshold: 0.4,
                                    confidence: 0.95, maxIters: 80), "eight")
    try model(CV.findFundamentalMat(a, bad), "robustF")
    try model(CV.findFundamentalMat(a, bad, params: params), "usacF")
    try model(CV.findEssentialMat(a, bad, cameraMatrix: k, prob: 0.98, threshold: 0.4, maxIters: 150), "pinholeE")
    var essential = Mat()
    var mask = try Mat(rows: a.rows, cols: 1, elements: [UInt8](repeating: 255, count: a.rows))
    try CV.findEssentialMat(a, bad, cameraMatrix: k, prob: 0.98, threshold: 0.4, maxIters: 150,
                            into: &essential, mask: &mask)
    try model((essential, mask), "pinholeE")
    try model(CV.findEssentialMat(a, b, focal: 220, pp: Point2d(x: 93, y: 68)), "focalE")
    try model(CV.findEssentialMat(first, second, cameraMatrix1: k, distCoeffs1: d,
                                   cameraMatrix2: k2, distCoeffs2: d2), "pairE")
    try model(CV.findEssentialMat(first, second, cameraMatrix1: k, cameraMatrix2: k2,
                                   distCoeff1: d, distCoeff2: d2, params: params), "usacE")
  }

  @Test func essentialDecomposition() throws {
    let parts = try CV.decomposeEssentialMat(input("essential"))
    // The four possible poses combine each rotation with either sign of t.
    // SVD backends can exchange the rotations independently of that sign.
    let actual = try doubles(parts.t), reference = try input("direction")
    let expected = try doubles(reference)
    try #require(parts.t.shape == reference.shape && parts.t.depth == reference.depth && parts.t.channels == 1)
    let sign = actual[0] * expected[0] < 0 ? -1.0 : 1.0
    // Remaining roundoff is from the double-precision SVD.
    let svd = Tolerance(maximum: 1e-12, share: 1)
    #expect(zip(actual, expected).allSatisfy { abs($0 - sign * $1) <= svd.maximum })
    let first = try input("candidateR1")
    let ordered = try CV.norm(parts.R1, first) < CV.norm(parts.R2, first)
    try expect(ordered ? parts.R1 : parts.R2, matches: "Generated/geometry/candidateR1", svd)
    try expect(ordered ? parts.R2 : parts.R1, matches: "Generated/geometry/candidateR2", svd)
  }

  /// Each column is a homogeneous point. Independent SVDs can negate individual columns.
  private func checkPoints(_ points: Mat, _ name: String) throws {
    let reference = try input(name)
    try #require(points.shape == reference.shape && points.rows == 4 && points.channels == 1 && points.depth == .float64)
    let actual = try doubles(points), expected = try doubles(reference)
    for i in 0..<points.cols {
      let w = 3 * points.cols + i
      let sign = actual[w] * expected[w] < 0 ? -1.0 : 1.0
      for row in 0..<4 {
        let j = row * points.cols + i
        // Double-precision triangulation of points with nonzero parallax.
        #expect(abs(actual[j] - sign * expected[j]) <= 1e-10, "\(name), column \(i), row \(row)")
      }
    }
  }

  @Test(arguments: CameraRows.allCases)
  func poseWithAndWithoutInlierAndDistanceMasks(_ rows: CameraRows) throws {
    let a = try rows.geometry("left"), b = try rows.geometry("right")
    let first = try rows.geometry("distorted1"), second = try rows.geometry("distorted2")
    let k = try rows.geometry("K1"), d = try rows.geometry("D1"), k2 = try rows.geometry("K2"), d2 = try rows.geometry("D2")
    let e = try rows.geometry("essential"), original = try input("poseMask")
    var mask = original
    var counts = [Double]()
    func checkPose(_ name: String, _ count: Int, _ r: Mat, _ t: Mat, _ updated: Mat? = nil) throws {
      counts.append(Double(count))
      // With two camera models the solver must estimate E from five-point samples.
      // With a supplied E, only double-precision decomposition roundoff remains.
      let tolerance = Tolerance(maximum: name.hasPrefix("pair") ? 1e-7 : 1e-11, share: 1)
      try expect(r, matches: "Generated/geometry/\(name)R", tolerance)
      try expect(t, matches: "Generated/geometry/\(name)T", tolerance)
      if let updated { try expect(updated, matches: "Generated/geometry/\(name)Mask") }
    }
    try CV.setRNGSeed(613)
    let pair = try CV.recoverPose(first, second, cameraMatrix1: k, distCoeffs1: d, cameraMatrix2: k2, distCoeffs2: d2)
    try checkPose("pair", pair.result, pair.R, pair.t)
    try expectProjective(pair.E, matches: "geometry/pairRecoveredE", tolerance: 1e-7)
    let fitted = try CV.recoverPose(first, second, cameraMatrix1: k, distCoeffs1: d, cameraMatrix2: k2,
                                    distCoeffs2: d2, prob: 0.99, threshold: 0.6, mask: &mask)
    try checkPose("pairMasked", fitted.result, fitted.R, fitted.t, mask)
    try expectProjective(fitted.E, matches: "geometry/pairMaskedE", tolerance: 1e-7)
    let one = try CV.recoverPose(e, points1: a, points2: b, cameraMatrix: k)
    try checkPose("single", one.result, one.R, one.t)
    mask = original
    let filtered = try CV.recoverPose(e, points1: a, points2: b, cameraMatrix: k, mask: &mask)
    try checkPose("singleMasked", filtered.result, filtered.R, filtered.t, mask)
    let center = Point2d(x: 93, y: 68)
    let focal = try CV.recoverPose(e, points1: a, points2: b, focal: 220, pp: center)
    try checkPose("focal", focal.result, focal.R, focal.t)
    mask = original
    let selected = try CV.recoverPose(e, points1: a, points2: b, focal: 220, pp: center, mask: &mask)
    try checkPose("focalMasked", selected.result, selected.R, selected.t, mask)
    let near = try CV.recoverPose(e, points1: a, points2: b, cameraMatrix: k, distanceThresh: 12)
    try checkPose("near", near.result, near.R, near.t)
    try checkPoints(near.triangulatedPoints, "nearPoints")
    mask = original
    let limited = try CV.recoverPose(e, points1: a, points2: b, cameraMatrix: k, distanceThresh: 12, mask: &mask)
    try checkPose("nearMasked", limited.result, limited.R, limited.t, mask)
    try checkPoints(limited.triangulatedPoints, "nearMaskedPoints")
    try expectNumbers(counts, "geometry/poseCounts")
    try expect(original, matches: "Generated/geometry/poseMask")
  }

  @Test(arguments: CameraRows.allCases)
  func epilinesTriangulationAndOptimalCorrection(_ rows: CameraRows) throws {
    let f = try rows.geometry("fundamental"), a = try rows.geometry("left"), b = try rows.geometry("right")
    let lines = try CV.computeCorrespondEpilines(b, whichImage: 2, F: f)
    // Double-precision normalization of the line equations.
    try expect(lines, matches: "Generated/geometry/lines", Tolerance(maximum: 1e-11, share: 1))
    let points = try CV.triangulatePoints(rows.geometry("viewMatrix1"), rows.geometry("viewMatrix2"), projPoints1: a, projPoints2: b)
    try checkPoints(points, "triangulated")
    let corrected = try CV.correctMatches(f, points1: input("row1"), points2: input("row2"))
    // The correction solves a sixth-degree polynomial, then transforms back to pixels.
    let root = Tolerance(maximum: 1e-7, share: 1)
    try expect(corrected.newPoints1, matches: "Generated/geometry/new1", root)
    try expect(corrected.newPoints2, matches: "Generated/geometry/new2", root)
    let p = try Mat(rows: 3, cols: 1, elements: [47.0, 21, 1])
    let q = try Mat(rows: 3, cols: 1, elements: [55.0, 24, 1])
    // The normalized distance combines several double-precision dot products.
    try expectNumbers([CV.sampsonDistance(rows.input(p), rows.input(q), F: f)], "geometry/sampson", tolerance: 1e-11)
  }

  @Test func invalidCorrespondencesAndProjectionSizes() throws {
    let wrong = try Mat(rows: 2, cols: 2, depth: .float64)
    #expect(throws: OpenCVError.self) { try CV.findEssentialMat(input("left"), wrong, cameraMatrix: input("K1")) }
    #expect(throws: OpenCVError.self) { try CV.decomposeEssentialMat(wrong) }
    #expect(throws: OpenCVError.self) {
      try CV.triangulatePoints(wrong, input("viewMatrix2"), projPoints1: input("left"), projPoints2: input("right"))
    }
  }
}
