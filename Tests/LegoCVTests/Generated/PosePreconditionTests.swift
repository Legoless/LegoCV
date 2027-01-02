import Testing
@testable import LegoCV

extension PreconditionTests {
  @Test func threePointsAndAnInitialPose() throws {
    let k = try fixture("Generated/poseCamera"), d = try fixture("Generated/poseDistortion")
    let world = try fixture("Generated/poseWorld").region(rows: 0..<3, cols: 0..<1)
    let image = try fixture("Generated/poseImage").region(rows: 0..<3, cols: 0..<1)
    let fish = try fixture("Generated/poseFishImage").region(rows: 0..<3, cols: 0..<1)
    let seedR = try fixture("Generated/poseGuessR"), seedT = try fixture("Generated/poseGuessT")
    var r = seedR, t = seedT
    refused { _ = try CV.solvePnP(world, imagePoints: image, cameraMatrix: k, distCoeffs: d) }
    let solved = try CV.solvePnP(world, imagePoints: image, cameraMatrix: k, distCoeffs: d, rvec: &r, tvec: &t)
    #expect(solved)
    // Iterative undistortion and the final linear solve use different math libraries on Linux.
    let tolerance = Tolerance(maximum: 2e-7, share: 1)
    try expect(r, matches: "Generated/poseMinimalR", tolerance)
    try expect(t, matches: "Generated/poseMinimalT", tolerance)
    r = seedR
    t = seedT
    let wide = try CV.fisheye.solvePnP(world, imagePoints: fish, cameraMatrix: k, distCoeffs: d, rvec: &r, tvec: &t)
    #expect(wide)
    try expect(r, matches: "Generated/poseFishMinimalR", tolerance)
    try expect(t, matches: "Generated/poseFishMinimalT", tolerance)

    let result = try CV.solvePnPGeneric(world, imagePoints: image, cameraMatrix: k, distCoeffs: d,
                                        useExtrinsicGuess: true, rvec: seedR, tvec: seedT)
    #expect(result.result == 1)
    try expect(seedR, matches: "Generated/poseGuessR")
    try expect(seedT, matches: "Generated/poseGuessT")
  }

  @Test func ransacUsesInputVectorsAndEmptiesUndefinedOutputs() throws {
    let k = try fixture("Generated/poseCamera"), d = try fixture("Generated/poseDistortion")
    let world = try fixture("Generated/poseWorld")
    let image = try fixture("Generated/poseImage"), fish = try fixture("Generated/poseFishImage")
    let row = try Mat(rows: 1, cols: 3, elements: [Float(0.2), -0.11, 0.04])
    let padded = try Mat(rows: 3, cols: 2, elements: [0.23, 1, -0.12, 1, 5, 1] as [Double])
    let column = try padded.region(rows: 0..<3, cols: 0..<1)
    var r = Mat(), t = column
    rejected { _ = try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: k, distCoeffs: d, rvec: &r, tvec: &t) }
    r = row
    t = try Mat(rows: 3, cols: 1)
    rejected { _ = try CV.fisheye.solvePnPRansac(world, imagePoints: fish, cameraMatrix: k, distCoeffs: d,
                                                 rvec: &r, tvec: &t) }
    r = row
    t = column
    let pin = try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: k, distCoeffs: d, rvec: &r, tvec: &t)
    #expect(pin.result && pin.inliers.elementCount == world.rows)
    // RANSAC samples single-precision coordinates before the double-precision refinement.
    let tolerance = Tolerance(maximum: 2e-6, share: 1)
    try expect(r, matches: "Generated/poseRobustR", tolerance)
    try expect(t, matches: "Generated/poseRobustT", tolerance)
    r = row
    t = column
    let wide = try CV.fisheye.solvePnPRansac(world, imagePoints: fish, cameraMatrix: k, distCoeffs: d,
                                              rvec: &r, tvec: &t)
    #expect(wide.result && wide.inliers.elementCount == world.rows)
    try expect(r, matches: "Generated/poseFishRobustR", tolerance)
    try expect(t, matches: "Generated/poseFishRobustT", tolerance)

    let coincident = try Mat(rows: 6, cols: 1, depth: .float32, channels: 3)
    let pixels = try Mat(rows: 6, cols: 1, depth: .float32, channels: 2)
    var inliers = pin.inliers
    let ok = try CV.solvePnPRansac(coincident, imagePoints: pixels, cameraMatrix: k, distCoeffs: d,
                                    iterationsCount: 1, flags: .p3p, into: &r, tvec: &t, inliers: &inliers)
    let failed = try CV.fisheye.solvePnPRansac(coincident, imagePoints: pixels, cameraMatrix: k, distCoeffs: d,
                                               iterationsCount: 1, flags: .p3p)
    try expectNumbers([ok, inliers.isEmpty, failed.result, failed.inliers.isEmpty].map { $0 ? 1 : 0 }, "poseFailure")
    #expect(r.isEmpty && t.isEmpty && failed.rvec.isEmpty && failed.tvec.isEmpty)
    r = try fixture("Generated/poseGuessR")
    t = try fixture("Generated/poseGuessT")
    let seeded = try CV.solvePnPRansac(coincident, imagePoints: pixels, cameraMatrix: k, distCoeffs: d,
                                       rvec: &r, tvec: &t, iterationsCount: 1, flags: .p3p)
    #expect(!seeded.result)
    try expect(r, matches: "Generated/poseGuessR")
    try expect(t, matches: "Generated/poseGuessT")
  }

  @Test func fisheyeDistortionIsFloatOrDouble() throws {
    let k = try fixture("Generated/poseCamera"), d = try fixture("Generated/poseDistortion")
    let world = try fixture("Generated/poseWorld"), image = try fixture("Generated/poseFishImage")
    let whole = try Mat(rows: 4, cols: 1, depth: .int32), short = try Mat(rows: 4, cols: 1, depth: .int16)
    let seedR = try fixture("Generated/poseGuessR"), seedT = try fixture("Generated/poseGuessT")
    for invalid in [whole, short] {
      rejected { _ = try CV.fisheye.undistortPoints(image, K: k, D: invalid) }
      rejected { _ = try CV.fisheye.distortPoints(image, K: k, D: invalid) }
      rejected { _ = try CV.fisheye.distortPoints(image, kundistorted: k, K: k, D: invalid) }
      rejected { _ = try CV.fisheye.solvePnP(world, imagePoints: image, cameraMatrix: k, distCoeffs: invalid) }
      rejected { _ = try CV.fisheye.solvePnPRansac(world, imagePoints: image, cameraMatrix: k, distCoeffs: invalid) }
      var r = seedR, t = seedT
      rejected { _ = try CV.fisheye.solvePnP(world, imagePoints: image, cameraMatrix: k, distCoeffs: invalid, rvec: &r, tvec: &t) }
      rejected {
        _ = try CV.fisheye.solvePnPRansac(world, imagePoints: image, cameraMatrix: k, distCoeffs: invalid, rvec: &r, tvec: &t)
      }
    }
    // Float coefficients work with a camera matrix of doubles. Converting them to doubles changes nothing.
    let float = try Mat(rows: 4, cols: 1, elements: [Float(0.25), -0.125, 0.0625, 0])
    let double = try Mat(rows: 4, cols: 1, elements: [0.25, -0.125, 0.0625, 0])
    #expect(try CV.fisheye.undistortPoints(image, K: k, D: float).elements(as: Double.self)
            == CV.fisheye.undistortPoints(image, K: k, D: double).elements())
    #expect(try CV.fisheye.solvePnP(world, imagePoints: image, cameraMatrix: k, distCoeffs: d).result)
  }

  @Test func distortionHasAtMostFourteenValues() throws {
    let k = try fixture("Generated/poseCamera")
    let world = try fixture("Generated/poseWorld"), image = try fixture("Generated/poseImage")
    let size = Size(width: 160, height: 120)
    for invalid in try [Mat(rows: 8, cols: 1, depth: .float64, channels: 2), Mat(rows: 1, cols: 14, depth: .float32, channels: 4)] {
      rejected { _ = try CV.undistortPoints(image, cameraMatrix: k, distCoeffs: invalid) }
      rejected { _ = try CV.undistortImagePoints(image, cameraMatrix: k, distCoeffs: invalid) }
      rejected { _ = try CV.solvePnP(world, imagePoints: image, cameraMatrix: k, distCoeffs: invalid) }
      rejected { _ = try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: k, distCoeffs: invalid) }
      rejected { _ = try CV.solvePnPGeneric(world, imagePoints: image, cameraMatrix: k, distCoeffs: invalid) }
      var camera = k, r = try fixture("Generated/poseGuessR"), t = try fixture("Generated/poseGuessT")
      rejected { _ = try CV.solvePnP(world, imagePoints: image, cameraMatrix: k, distCoeffs: invalid, rvec: &r, tvec: &t) }
      rejected { _ = try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: k, distCoeffs: invalid, rvec: &r, tvec: &t) }
      rejected { _ = try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: &camera, distCoeffs: invalid, params: UsacParams()) }
      let three = try [world, image].map { try $0.reshaped(to: [$0.rows * $0.cols, 1]).region(rows: 0..<3, cols: 0..<1) }
      rejected { _ = try CV.solveP3P(three[0], imagePoints: three[1], cameraMatrix: k, distCoeffs: invalid, flags: .p3p) }
      refused { try CV.solvePnPRefineVVS(world, imagePoints: image, cameraMatrix: k, distCoeffs: invalid, rvec: &r, tvec: &t) }
      refused { try CV.solvePnPRefineLM(world, imagePoints: image, cameraMatrix: k, distCoeffs: invalid, rvec: &r, tvec: &t) }
      rejected {
        _ = try CV.findEssentialMat(image, image, cameraMatrix1: k, cameraMatrix2: k, distCoeff1: Mat(), distCoeff2: invalid,
                                    params: UsacParams())
      }
      rejected { _ = try CV.getOptimalNewCameraMatrix(k, distCoeffs: invalid, imageSize: size, alpha: 0.5) }
      rejected {
        _ = try CV.findEssentialMat(image, image, cameraMatrix1: k, distCoeffs1: invalid, cameraMatrix2: k, distCoeffs2: Mat())
      }
      rejected {
        _ = try CV.recoverPose(image, image, cameraMatrix1: k, distCoeffs1: Mat(), cameraMatrix2: k, distCoeffs2: invalid)
      }
    }
    for count in [0, 4, 5, 8, 12, 14] {
      let zeros = try Mat(rows: count, cols: count == 0 ? 0 : 1, depth: .float64)
      #expect(try CV.undistortPoints(image, cameraMatrix: k, distCoeffs: zeros).elementCount == image.elementCount)
    }
  }

  @Test func iterativeUndistortionNeedsAnEnd() throws {
    let k = try fixture("Generated/poseCamera"), d = try fixture("Generated/poseDistortion")
    let world = try fixture("Generated/poseWorld"), fish = try fixture("Generated/poseFishImage")
    let image = try fixture("Generated/poseImage")
    for epsilon in [0, -1, Double.nan] {
      let endless = TermCriteria(type: .eps, maxCount: 5, epsilon: epsilon)
      rejected { _ = try CV.undistortPoints(image, cameraMatrix: k, distCoeffs: d, criteria: endless) }
      rejected { _ = try CV.undistortImagePoints(image, cameraMatrix: k, distCoeffs: d, criteria: endless) }
      rejected { _ = try CV.fisheye.undistortPoints(fish, K: k, D: d, criteria: endless) }
      rejected { _ = try CV.fisheye.solvePnP(world, imagePoints: fish, cameraMatrix: k, distCoeffs: d, criteria: endless) }
      rejected { _ = try CV.fisheye.solvePnPRansac(world, imagePoints: fish, cameraMatrix: k, distCoeffs: d, criteria: endless) }
      var r = try fixture("Generated/poseGuessR"), t = try fixture("Generated/poseGuessT")
      rejected {
        _ = try CV.fisheye.solvePnP(world, imagePoints: fish, cameraMatrix: k, distCoeffs: d, rvec: &r, tvec: &t, criteria: endless)
      }
      rejected {
        _ = try CV.fisheye.solvePnPRansac(world, imagePoints: fish, cameraMatrix: k, distCoeffs: d, rvec: &r, tvec: &t,
                                          criteria: endless)
      }
    }
    // A maximum count ends the loop even if the epsilon never can.
    for criteria in [TermCriteria(type: .eps, epsilon: 1e-8), TermCriteria(type: [.count, .eps], maxCount: 20, epsilon: 0)] {
      #expect(try CV.undistortPoints(image, cameraMatrix: k, distCoeffs: d, criteria: criteria).rows == image.rows)
      #expect(try CV.fisheye.undistortPoints(fish, K: k, D: d, criteria: criteria).rows == fish.rows)
    }
  }

  @Test func ransacGuessesAreTwoVectorsOfThreeNumbers() throws {
    let k = try fixture("Generated/poseCamera"), d = try fixture("Generated/poseDistortion")
    let world = try fixture("Generated/poseWorld"), image = try fixture("Generated/poseImage")
    let fish = try fixture("Generated/poseFishImage")
    let r = try fixture("Generated/poseGuessR"), t = try fixture("Generated/poseGuessT")
    for invalid in try [Mat(rows: 3, cols: 1, depth: .int32), Mat(rows: 2, cols: 1, depth: .float64), Mat()] {
      for (first, second) in [(invalid, t), (r, invalid)] {
        var rvec = first, tvec = second
        rejected { _ = try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: k, distCoeffs: d, rvec: &rvec, tvec: &tvec) }
        rejected {
          _ = try CV.fisheye.solvePnPRansac(world, imagePoints: fish, cameraMatrix: k, distCoeffs: d, rvec: &rvec, tvec: &tvec)
        }
      }
    }
  }

  @Test func genericPoseReadsRegionsOfLargerMatrices() throws {
    let k = try fixture("Generated/poseCamera"), d = try fixture("Generated/poseDistortion")
    let world = try fixture("Generated/poseWorld"), image = try fixture("Generated/poseImage")
    let count = world.rows * world.cols
    let objects = try world.reshaped(to: [count, 1]), points = try image.reshaped(to: [count, 1])
    func solve(_ objects: Mat, _ points: Mat) throws -> [Double] {
      let pose = try CV.solvePnPGeneric(objects, imagePoints: points, cameraMatrix: k, distCoeffs: d, flags: .epnp)
      return try (pose.rvecs + pose.tvecs).flatMap { try $0.elements(as: Double.self) }
    }
    let expected = try solve(objects, points)
    #expect(expected.count == 6)
    let padded = try withoutCopiedArguments {
      try [solve(paddedCameraRows(objects), points), solve(objects, paddedCameraRows(points))]
    }
    #expect(padded == [expected, expected])
  }

  @Test func fisheyeMapsReadARegionOfALargerDistortion() throws {
    let k = try fixture("Generated/poseCamera"), d = try fixture("Generated/poseDistortion")
    let size = Size(width: 160, height: 120)
    let image = try Mat(rows: 120, cols: 160, elements: (0..<(120 * 160)).map { UInt8(truncatingIfNeeded: $0 &* 7) })
    let column = try d.reshaped(to: [4, 1])
    func maps(_ distortion: Mat) throws -> [Float] {
      let maps = try CV.fisheye.initUndistortRectifyMap(k, D: distortion, R: Mat(), P: k, size: size, m1type: MatType(.float32))
      return try maps.map1.elements(as: Float.self) + maps.map2.elements()
    }
    let padded = try paddedCameraRows(column)
    #expect(try maps(padded) == maps(column))
    #expect(try CV.fisheye.undistortImage(image, K: k, D: padded, knew: k).elements(as: UInt8.self)
            == CV.fisheye.undistortImage(image, K: k, D: column, knew: k).elements())
  }
}
