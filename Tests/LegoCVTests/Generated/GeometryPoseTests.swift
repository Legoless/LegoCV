import Testing
import LegoCV

@Suite(.checksKeptArguments) struct GeometryPoseTests {
  @Test(arguments: CameraRows.allCases)
  func threePointsNeedTheInitialPose(_ rows: CameraRows) throws {
    let world = try rows.input(Mat(rows: 3, cols: 3, elements: [0.0, 0, 0, 1, 0, 1, 0, 2, -1]))
    let image = try rows.input(Mat(rows: 3, cols: 2, elements: [31.0, 21, 51, 21, 31, 69]))
    let camera = try rows.input(Mat(rows: 3, cols: 3, elements: [120.0, 0, 31, 0, 96, 21, 0, 0, 1]))
    var r = try rows.input(Mat(rows: 3, cols: 1, elements: [0.01, 0, 0]))
    var t = try rows.input(Mat(rows: 3, cols: 1, elements: [0.1, 0, 4.9]))
    let original = r
    let solved = try CV.solvePnP(world, imagePoints: image, cameraMatrix: camera, distCoeffs: Mat(),
                                 rvec: &r, tvec: &t)
    try expectNumbers([solved ? 1 : 0], "geometry/initialPose")
    // The near-zero Rodrigues vector amplifies the last update of this minimal fit.
    // The built-in solver differs from LAPACK by up to 5e-8 on x86_64.
    let pose = Tolerance(maximum: 1e-7, share: 1)
    try expect(r, matches: "Generated/geometry/initialRotation", pose)
    try expect(t, matches: "Generated/geometry/initialTranslation", pose)
    #expect(try original.elements(as: Double.self) == [0.01, 0, 0])
    #expect(throws: OpenCVError.self) {
      try CV.solvePnP(world, imagePoints: image, cameraMatrix: camera, distCoeffs: Mat())
    }
    var empty = Mat()
    #expect(throws: OpenCVError.self) {
      try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: camera, distCoeffs: Mat(),
                            rvec: &empty, tvec: &t)
    }
  }
}

extension GeometryPoseTests {
  private struct Scene {
    let k, d, r, t, world: Mat
    init(_ rows: CameraRows = .packed) throws {
      k = try rows.geometry("k")
      d = try rows.geometry("distortion")
      r = try rows.geometry("r")
      t = try rows.geometry("t")
      world = try rows.geometry("world")
    }
  }

  // Double-precision trigonometry, derivatives and matrix factorizations round
  // differently with fused multiply-add or a different math library.
  private var arithmetic: Tolerance { Tolerance(maximum: 1e-10, share: 1) }

  @Test(arguments: CameraRows.allCases)
  func decompositionAndPoseJacobians(_ rows: CameraRows) throws {
    let s = try Scene(rows)
    let rotation = try CV.Rodrigues(s.r)
    try expect(rotation.dst, matches: "Generated/geometry/rodrigues", arithmetic)
    try expect(rotation.jacobian, matches: "Generated/geometry/rodriguesJ", arithmetic)
    let rq = try CV.RQDecomp3x3(rows.geometry("cameraRotation"))
    try expectNumbers([rq.result.v0, rq.result.v1, rq.result.v2], "geometry/rqEuler", tolerance: arithmetic.maximum)
    let decomposition = try CV.decomposeProjectionMatrix(rows.geometry("projection"))
    for (name, value) in [
      ("rqK", rq.mtxR), ("rqQ", rq.mtxQ), ("rqX", rq.qx), ("rqY", rq.qy), ("rqZ", rq.qz),
      ("decomposedK", decomposition.cameraMatrix), ("decomposedR", decomposition.rotMatrix),
      ("decomposedX", decomposition.rotMatrixX), ("decomposedY", decomposition.rotMatrixY),
      ("decomposedZ", decomposition.rotMatrixZ), ("decomposedAngles", decomposition.eulerAngles)
    ] {
      try expect(value, matches: "Generated/geometry/\(name)", arithmetic)
    }
    try expectProjective(decomposition.transVect, matches: "geometry/decomposedT", tolerance: arithmetic.maximum)
    let derivatives = try CV.matMulDeriv(s.k, B: s.t)
    try expect(derivatives.dABdA, matches: "Generated/geometry/derivativeA")
    try expect(derivatives.dABdB, matches: "Generated/geometry/derivativeB")
    let r2 = try rows.input(Mat(rows: 3, cols: 1, elements: [0.02, 0.07, -0.12]))
    let t2 = try rows.input(Mat(rows: 3, cols: 1, elements: [0.3, -0.25, 0.1]))
    let c = try CV.composeRT(s.r, tvec1: s.t, rvec2: r2, tvec2: t2)
    try expect(c.rvec3, matches: "Generated/geometry/composedR", arithmetic)
    try expect(c.tvec3, matches: "Generated/geometry/composedT", arithmetic)
    try expectViews([c.dr3dr1, c.dr3dt1, c.dr3dr2, c.dr3dt2, c.dt3dr1, c.dt3dt1, c.dt3dr2, c.dt3dt2],
                    matches: "geometry/composedDerivatives", arithmetic.maximum)
  }

  @Test(arguments: CameraRows.allCases)
  func pinholeProjectionAndCameraParameters(_ rows: CameraRows) throws {
    let s = try Scene(rows)
    let pin = try CV.projectPoints(s.world, rvec: s.r, tvec: s.t, cameraMatrix: s.k, distCoeffs: s.d)
    try expect(pin.imagePoints, matches: "Generated/geometry/image", arithmetic)
    try expect(pin.jacobian, matches: "Generated/geometry/projectJ", arithmetic)
    var reused = Mat()
    var jacobian = try Mat(shape: pin.jacobian.shape, elements: [Double](repeating: 31, count: pin.jacobian.elementCount))
    try CV.projectPoints(s.world, rvec: s.r, tvec: s.t, cameraMatrix: s.k, distCoeffs: s.d,
                         into: &reused, jacobian: &jacobian)
    try expect(reused, matches: "Generated/geometry/image", arithmetic)
    try expect(jacobian, matches: "Generated/geometry/projectJ", arithmetic)
    let fixed = try CV.projectPointsSepJ(s.world, rvec: s.r, tvec: s.t, cameraMatrix: s.k, distCoeffs: s.d, aspectRatio: 1.25)
    for (name, value) in [("fixedAspect", fixed.imagePoints), ("dpdr", fixed.dpdr), ("dpdt", fixed.dpdt),
                          ("dpdf", fixed.dpdf), ("dpdc", fixed.dpdc), ("dpdk", fixed.dpdk), ("dpdo", fixed.dpdo)] {
      try expect(value, matches: "Generated/geometry/\(name)", arithmetic)
    }
    let size = Size(width: 180, height: 140)
    let m = try CV.calibrationMatrixValues(s.k, imageSize: size, apertureWidth: 12, apertureHeight: 7)
    try expectNumbers([m.fovx, m.fovy, m.focalLength, m.principalPoint.x, m.principalPoint.y, m.aspectRatio],
                      "geometry/cameraValues", tolerance: arithmetic.maximum)
    let centered = try CV.getDefaultNewCameraMatrix(s.k, imgsize: Size(width: 191, height: 157), centerPrincipalPoint: true)
    try expect(centered, matches: "Generated/geometry/recentered")
    let optimal = try CV.getOptimalNewCameraMatrix(s.k, distCoeffs: s.d, imageSize: size, alpha: 0.6,
                                                  newImgSize: Size(width: 190, height: 160))
    let roi = optimal.validPixROI
    try expectNumbers([roi.x, roi.y, roi.width, roi.height].map(Double.init), "geometry/optimalROI")
    // The undistorted border is sampled at single-precision pixel positions.
    try expect(optimal.result, matches: "Generated/geometry/optimal", Tolerance(maximum: 3e-5, share: 1))
    let observations = try rows.input(fixed.imagePoints)
    try expect(CV.undistortPoints(observations, cameraMatrix: s.k, distCoeffs: s.d),
               matches: "Generated/geometry/normalRays", arithmetic)
    try expect(CV.undistortImagePoints(observations, cameraMatrix: s.k, distCoeffs: s.d),
               matches: "Generated/geometry/pixels", arithmetic)
  }

  @Test(arguments: CameraRows.allCases)
  func scalarCoordinateRowsProjectAndUndistort(_ rows: CameraRows) throws {
    let s = try Scene(rows)
    let world = try rows.input(s.world.reshaped(to: [s.world.rows, 3], channels: 1))
    let pin = try CV.projectPoints(world, rvec: s.r, tvec: s.t, cameraMatrix: s.k, distCoeffs: s.d)
    try expect(pin.imagePoints, matches: "Generated/geometry/image", arithmetic)
    try expect(pin.jacobian, matches: "Generated/geometry/projectJ", arithmetic)
    let fixed = try fixture("Generated/geometry/fixedAspect")
    let image = try rows.input(fixed.reshaped(to: [fixed.rows, 2], channels: 1))
    try expect(CV.undistortPoints(image, cameraMatrix: s.k, distCoeffs: s.d),
               matches: "Generated/geometry/normalRays", arithmetic)
    try expect(CV.undistortImagePoints(image, cameraMatrix: s.k, distCoeffs: s.d),
               matches: "Generated/geometry/pixels", arithmetic)
  }

  @Test func rectificationMapFormatsAndUnwrittenFractions() throws {
    let s = try Scene()
    let size = Size(width: 5, height: 3)
    let rotation = try fixture("Generated/geometry/rodrigues")
    let format = MatType(.int16, channels: 2)
    var xy = Mat()
    var fractions = try Mat(rows: 3, cols: 5, elements: [UInt16](repeating: 65535, count: 15))
    try CV.initInverseRectificationMap(s.k, distCoeffs: s.d, R: rotation, newCameraMatrix: s.k,
                                       size: size, m1type: format, into: &xy, map2: &fractions)
    try expect(xy, matches: "Generated/geometry/inverseCoordinates")
    try expect(fractions, matches: "Generated/geometry/inverseFractions")
    let fresh = try CV.initInverseRectificationMap(s.k, distCoeffs: s.d, R: rotation, newCameraMatrix: s.k,
                                                   size: size, m1type: format)
    try expect(fresh.map1, matches: "Generated/geometry/inverseCoordinates")
    try expect(fresh.map2, matches: "Generated/geometry/inverseFractions")
    let fish = try CV.fisheye.initUndistortRectifyMap(s.k, D: s.d, R: s.r, P: s.k, size: size,
                                                     m1type: MatType(.float32))
    // The rays pass through an SVD inverse before being rounded to Float coordinates.
    let rounding = Tolerance(maximum: 5e-6, share: 1)
    try expect(fish.map1, matches: "Generated/geometry/fishMapX", rounding)
    try expect(fish.map2, matches: "Generated/geometry/fishMapY", rounding)
    // CV_8U has type code zero. OpenCV allocates fixed-point maps but fills neither one.
    #expect(throws: OpenCVError.self) {
      try CV.fisheye.initUndistortRectifyMap(s.k, D: s.d, R: s.r, P: s.k, size: size, m1type: MatType(.uint8))
    }
  }

  @Test(arguments: CameraRows.allCases)
  func poseSolversWithOutliersAndInitialGuesses(_ rows: CameraRows) throws {
    let s = try Scene(rows)
    let image = try rows.geometry("image")
    // The double-precision iterative solve and the P3P polynomial roots use
    // different linear algebra implementations on Apple platforms and Linux.
    let solve = 1e-8
    let pose = try CV.solvePnP(s.world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d)
    try expectViews([pose.rvec, pose.tvec], matches: "geometry/pnp", solve)
    let first = try s.world.region(rows: 0..<4, cols: 0..<1)
    let observations = try image.region(rows: 0..<4, cols: 0..<1)
    let candidates = try CV.solveP3P(first, imagePoints: observations, cameraMatrix: s.k, distCoeffs: s.d, flags: .ap3p)
    try expectViews(candidates.rvecs, matches: "geometry/p3pR", solve)
    try expectViews(candidates.tvecs, matches: "geometry/p3pT", solve)
    let generic = try CV.solvePnPGeneric(s.world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d,
                                         useExtrinsicGuess: true, rvec: s.r, tvec: s.t)
    try expectViews(generic.rvecs, matches: "geometry/genericR", solve)
    try expectViews(generic.tvecs, matches: "geometry/genericT", solve)
    try expect(generic.reprojectionError, matches: "Generated/geometry/genericError", arithmetic)

    // RANSAC converts the matches to Float before solving. Keep the membership exact.
    let robust = 2e-6
    let bad = try rows.geometry("outlier")
    try CV.setRNGSeed(713)
    let result = try CV.solvePnPRansac(s.world, imagePoints: bad, cameraMatrix: s.k, distCoeffs: s.d,
                                      iterationsCount: 80, reprojectionError: 0.5, confidence: 0.97)
    try expectViews([result.rvec, result.tvec], matches: "geometry/ransac", robust)
    try expect(result.inliers, matches: "Generated/geometry/ransacInliers")
    var rotation = Mat(), translation = Mat()
    var inliers = try Mat(shape: result.inliers.shape, elements: [Int32](repeating: -1, count: result.inliers.elementCount))
    let reused = try CV.solvePnPRansac(s.world, imagePoints: bad, cameraMatrix: s.k, distCoeffs: s.d,
                                       iterationsCount: 80, reprojectionError: 0.5, confidence: 0.97,
                                       into: &rotation, tvec: &translation, inliers: &inliers)
    #expect(reused == result.result)
    try expectViews([rotation, translation], matches: "geometry/ransac", robust)
    try expect(inliers, matches: "Generated/geometry/ransacInliers")
    // A row of floats is also a valid guess. OpenCV allocates column vectors of doubles internally.
    let vector = try Mat(rows: 1, cols: 3, elements: [Float(0.17), -0.09, 0.06])
    var r = try rows == .packed ? vector : rows.input(vector.reshaped(to: [3, 1]))
    var t = try rows.geometry("t")
    let seeded = try CV.solvePnPRansac(s.world, imagePoints: bad, cameraMatrix: s.k, distCoeffs: s.d, rvec: &r, tvec: &t)
    try expectViews([r, t], matches: "geometry/seeded", robust)
    try expect(seeded.inliers, matches: "Generated/geometry/seededInliers")
    var params = try UsacParams()
    params.randomGeneratorState = 35
    params.threshold = 0.6
    var camera = s.k
    let usac = try CV.solvePnPRansac(s.world, imagePoints: bad, cameraMatrix: &camera, distCoeffs: s.d, params: params)
    try expectViews([usac.rvec, usac.tvec], matches: "geometry/usac", robust)
    try expect(usac.inliers, matches: "Generated/geometry/usacInliers")
    try expect(camera, matches: "Generated/geometry/usacCamera", arithmetic)
    let status = [pose.result ? 1 : 0, candidates.result, generic.result, result.result ? 1 : 0,
                  seeded.result ? 1 : 0, usac.result ? 1 : 0]
    try expectNumbers(status.map(Double.init), "geometry/solvers")
  }

  @Test(arguments: CameraRows.allCases)
  func threePointGuessesStayImmutableUnlessPassedInout(_ rows: CameraRows) throws {
    let s = try Scene(rows)
    let world = try rows.geometry("minimalWorld")
    let image = try rows.geometry("minimalImage")
    let fish = try rows.geometry("minimalFishImage")
    let r = try rows.geometry("minimalGuessR"), t = try rows.geometry("minimalGuessT")
    let rotation = try r.elements(as: Double.self), translation = try t.elements(as: Double.self)
    var fishR = r, fishT = t
    // Three iterative correspondences only suffice when the native guess flag is true.
    #expect(throws: OpenCVError.self) {
      try CV.solvePnPGeneric(world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d, rvec: r, tvec: t)
    }
    #expect(throws: OpenCVError.self) {
      try CV.fisheye.solvePnP(world, imagePoints: fish, cameraMatrix: s.k, distCoeffs: s.d)
    }
    let generic = try CV.solvePnPGeneric(world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d,
                                         useExtrinsicGuess: true, rvec: r, tvec: t)
    #expect(try r.elements(as: Double.self) == rotation)
    #expect(try t.elements(as: Double.self) == translation)
    #expect(try fishR.elements(as: Double.self) == rotation)
    #expect(try fishT.elements(as: Double.self) == translation)
    // With identical observations, OpenCV 5.1 stops after three Levenberg-Marquardt
    // steps. The geodesic correction uses a finite difference (h = 1e-4). Across
    // macOS and both Linux CPUs, native fits differ by up to 4.94e-8 in the pose
    // and 1.89e-8 pixels in the RMS. The input estimates above must match exactly.
    try expectViews(generic.rvecs, matches: "geometry/minimalGenericR", 6e-8)
    try expectViews(generic.tvecs, matches: "geometry/minimalGenericT", 6e-8)
    try expect(generic.reprojectionError, matches: "Generated/geometry/minimalGenericError",
               Tolerance(maximum: 2.5e-8, share: 1))
    let solved = try CV.fisheye.solvePnP(world, imagePoints: fish, cameraMatrix: s.k, distCoeffs: s.d,
                                         rvec: &fishR, tvec: &fishT)
    // The undistorted pixels agree exactly. Solving with those pixels and no
    // distortion gives a larger final-step difference, up to 1.30e-7 in translation.
    try expectViews([fishR, fishT], matches: "geometry/minimalFisheye", 1.5e-7)
    try expectNumbers([Double(generic.result), solved ? 1 : 0], "geometry/minimalSolvers")
    #expect(try r.elements(as: Double.self) == rotation)
    #expect(try t.elements(as: Double.self) == translation)
  }

  @Test(arguments: CameraRows.allCases)
  func failedPoseDoesNotExposeUninitializedVectors(_ rows: CameraRows) throws {
    let s = try Scene(rows)
    let world = try rows.input(Mat(rows: 6, cols: 1, depth: .float32, channels: 3))
    let image = try rows.input(Mat(rows: 6, cols: 1, depth: .float32, channels: 2))
    try CV.setRNGSeed(713)
    var r = try s.r.copy(), t = try s.t.copy(), inliers = Mat()
    let pin = try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d,
                                    iterationsCount: 1, flags: .p3p, into: &r, tvec: &t, inliers: &inliers)
    let fish = try CV.fisheye.solvePnPRansac(world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d,
                                            iterationsCount: 1, flags: .p3p)
    try expectNumbers([pin, inliers.isEmpty, fish.result, fish.inliers.isEmpty].map { $0 ? 1 : 0 }, "geometry/noPose")
    #expect(r.isEmpty && t.isEmpty)
    #expect(fish.rvec.isEmpty && fish.tvec.isEmpty)
    r = try rows.geometry("r")
    t = try rows.geometry("t")
    let seeded = try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d,
                                       rvec: &r, tvec: &t, iterationsCount: 1, flags: .p3p)
    try expectNumbers([seeded.result, seeded.inliers.isEmpty].map { $0 ? 1 : 0 }, "geometry/noPoseSeeded")
    try expectViews([r, t], matches: "geometry/unsolvedEstimate", 0)
    r = try rows.geometry("r")
    t = try rows.geometry("t")
    let seededFish = try CV.fisheye.solvePnPRansac(world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d,
                                                   rvec: &r, tvec: &t, iterationsCount: 1, flags: .p3p)
    try expectNumbers([seededFish.result, seededFish.inliers.isEmpty].map { $0 ? 1 : 0 }, "geometry/noFishPoseSeeded")
    try expectViews([r, t], matches: "geometry/unsolvedFishEstimate", 0)
  }

  @Test(arguments: CameraRows.allCases)
  func iterativeRefinementMutatesBothVectors(_ rows: CameraRows) throws {
    let s = try Scene(rows)
    let image = try rows.geometry("image")
    let guessR = try CV.add(s.r, Scalar(0.015))
    let guessT = try CV.subtract(s.t, Scalar(0.025))
    let steps = TermCriteria(type: .count, maxCount: 3, epsilon: 0)
    var r = try rows.input(guessR), t = try rows.input(guessT)
    try CV.solvePnPRefineLM(s.world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d,
                            rvec: &r, tvec: &t, criteria: steps)
    // After three updates the LM damped normal equations differ by about 1e-8
    // between x86_64 and arm64. VVS solves the interaction matrix by SVD.
    try expectViews([r, t], matches: "geometry/lm", 2e-8)
    r = try rows.input(guessR)
    t = try rows.input(guessT)
    try CV.solvePnPRefineVVS(s.world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d,
                             rvec: &r, tvec: &t, criteria: steps, vvsLambda: 0.75)
    try expectViews([r, t], matches: "geometry/vvs", 1e-9)
  }

  @Test(arguments: CameraRows.allCases)
  func fisheyeProjectionAndJacobian(_ rows: CameraRows) throws {
    let s = try Scene(rows)
    let projected = try CV.fisheye.projectPoints(s.world, rvec: s.r, tvec: s.t, K: s.k, D: s.d)
    try expect(projected.imagePoints, matches: "Generated/geometry/fishImage", arithmetic)
    try expect(projected.jacobian, matches: "Generated/geometry/fishJ", arithmetic)
  }

  @Test(arguments: CameraRows.allCases)
  func fisheyeDistortionAndNewIntrinsics(_ rows: CameraRows) throws {
    let s = try Scene(rows)
    let image = try rows.geometry("fishImage")
    let rays = try CV.fisheye.undistortPoints(image, K: s.k, D: s.d)
    try expect(rays, matches: "Generated/geometry/fishRays", arithmetic)
    try expect(CV.fisheye.distortPoints(rows.input(rays), K: s.k, D: s.d, alpha: 0.03),
               matches: "Generated/geometry/fishDistorted", arithmetic)
    let sourceK = try rows.geometry("sourceK")
    try expect(CV.fisheye.distortPoints(image, kundistorted: sourceK, K: s.k, D: s.d),
               matches: "Generated/geometry/fishReprojected", arithmetic)
    let k = try CV.fisheye.estimateNewCameraMatrixForUndistortRectify(
      s.k, D: s.d, imageSize: Size(width: 180, height: 140), R: s.r, balance: 0.35,
      newSize: Size(width: 150, height: 100), fovScale: 1.2)
    try expect(k, matches: "Generated/geometry/fishCamera", arithmetic)
  }

  @Test(arguments: CameraRows.allCases)
  func fisheyePoseAndConsensus(_ rows: CameraRows) throws {
    let s = try Scene(rows)
    let image = try rows.geometry("fishImage")
    let pose = try CV.fisheye.solvePnP(s.world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d)
    var r = try rows.geometry("r"), t = try rows.geometry("t")
    let seeded = try CV.fisheye.solvePnP(s.world, imagePoints: image, cameraMatrix: s.k, distCoeffs: s.d,
                                         rvec: &r, tvec: &t)
    // Iterative undistortion and PnP both stop at finite precision.
    try expectViews([pose.rvec, pose.tvec], matches: "geometry/fishPose", 1e-8)
    try expectViews([r, t], matches: "geometry/fishGuess", 1e-8)
    let bad = try rows.geometry("fishOutlier")
    try CV.setRNGSeed(123)
    let robust = try CV.fisheye.solvePnPRansac(s.world, imagePoints: bad, cameraMatrix: s.k, distCoeffs: s.d)
    r = try rows.geometry("r")
    t = try rows.geometry("t")
    let refined = try CV.fisheye.solvePnPRansac(s.world, imagePoints: bad, cameraMatrix: s.k, distCoeffs: s.d,
                                                 rvec: &r, tvec: &t, iterationsCount: 90, reprojectionError: 0.8,
                                                 confidence: 0.98)
    // As with pinhole RANSAC the sampling stage works in single precision.
    try expectViews([robust.rvec, robust.tvec], matches: "geometry/fishRansac", 2e-6)
    try expectViews([r, t], matches: "geometry/fishSeeded", 2e-6)
    try expect(robust.inliers, matches: "Generated/geometry/fishInliers")
    try expect(refined.inliers, matches: "Generated/geometry/fishSeededInliers")
    try expectNumbers([pose.result, seeded, robust.result, refined.result].map { $0 ? 1 : 0 }, "geometry/fishSolvers")
  }

  @Test(arguments: CameraRows.allCases)
  func freshPoseDestinationsDiscardOldPixelsAndDetachAliases(_ rows: CameraRows) throws {
    let s = try Scene(rows)
    var r = s.t, t = s.r
    let solved = try CV.solvePnP(s.world, imagePoints: rows.geometry("image"),
                                 cameraMatrix: s.k, distCoeffs: s.d, into: &r, tvec: &t)
    #expect(solved)
    // Same iterative solver and cross-platform rounding as the tuple-returning form.
    try expectViews([r, t], matches: "geometry/pnp", 1e-8)
    try expect(s.t, matches: "Generated/geometry/t")
    try expect(s.r, matches: "Generated/geometry/r")
  }

  @Test func rejectsInvalidProjectionAndDistortion() throws {
    let s = try Scene()
    let wrong = try Mat(rows: 2, cols: 2, depth: .float64)
    #expect(throws: OpenCVError.self) { try CV.Rodrigues(wrong) }
    #expect(throws: OpenCVError.self) { try CV.projectPoints(s.world, rvec: s.r, tvec: s.t, cameraMatrix: wrong, distCoeffs: s.d) }
    #expect(throws: OpenCVError.self) { try CV.fisheye.undistortPoints(s.world, K: s.k, D: s.d) }
    #expect(throws: OpenCVError.self) { try CV.solveP3P(s.world, imagePoints: wrong, cameraMatrix: s.k, distCoeffs: s.d, flags: .p3p) }
  }
}
