import LegoCV
import Testing

@Suite(.checksKeptArguments) struct CalibTests {
  let size = Size(width: 320, height: 240)

  // Board observations have Float precision. Focal lengths in pixels amplify
  // differences in the least-squares updates on different LAPACK implementations.
  private let intrinsics = Tolerance(maximum: 1e-4, share: 1)
  // Poses and reprojection errors are smaller and solved in double precision.
  private let fit = Tolerance(maximum: 2e-6, share: 1)

  private func input(_ name: String) throws -> Mat { try fixture("Generated/calib/\(name)") }

  private func views(_ name: String) throws -> [Mat] {
    let stack = try input(name)
    let shape = Array(stack.shape.dropFirst())
    return try (0..<stack.shape[0]).map { i in
      try stack.region([i..<(i + 1)] + shape.map { 0..<$0 }).reshaped(to: shape)
    }
  }

  private func checkSingle(
    _ name: String, _ rms: Double, _ k: Mat, _ d: Mat, _ rotations: [Mat], _ translations: [Mat]
  ) throws {
    try expectNumbers([rms], "calib/\(name)RMS", tolerance: fit.maximum)
    try expect(k, matches: "Generated/calib/\(name)K", intrinsics)
    try expect(d, matches: "Generated/calib/\(name)D", fit)
    try expectViews(rotations, matches: "calib/\(name)R", fit.maximum)
    try expectViews(translations, matches: "calib/\(name)T", fit.maximum)
  }

  @Test func fixedAndReleasedCalibrationBoards() throws {
    let left = try views("left")
    let objects = try Array(repeating: input("board"), count: left.count)
    try expect(CV.initCameraMatrix2D(objects, imagePoints: left, imageSize: size, aspectRatio: 0),
               matches: "Generated/calib/initial", intrinsics)
    let flags: CalibrationFlags = [.useIntrinsicGuess, .fixK2, .fixK3, .zeroTangentDist, .disableSchurComplement]
    let criteria = TermCriteria(type: [.count, .eps], maxCount: 15, epsilon: 1e-10)
    var guess = try input("k1")
    try guess.setElement(289.0, at: [0, 0])
    let distortion = try input("d1")
    var k = guess, d = distortion
    let fixed = try CV.calibrateCamera(objects, imagePoints: left, imageSize: size, cameraMatrix: &k,
                                       distCoeffs: &d, flags: flags, criteria: criteria)
    try checkSingle("fixed", fixed.result, k, d, fixed.rvecs, fixed.tvecs)
    k = guess
    d = distortion
    let extended = try CV.calibrateCameraExtended(objects, imagePoints: left, imageSize: size, cameraMatrix: &k,
                                                  distCoeffs: &d, flags: flags, criteria: criteria)
    try checkSingle("fixedExtended", extended.result, k, d, extended.rvecs, extended.tvecs)
    try expect(extended.stdDeviationsIntrinsics, matches: "Generated/calib/fixedExtendedIntrinsics", intrinsics)
    try expect(extended.stdDeviationsExtrinsics, matches: "Generated/calib/fixedExtendedExtrinsics", fit)
    try expect(extended.perViewErrors, matches: "Generated/calib/fixedExtendedErrors", fit)
    k = guess
    d = distortion
    let released = try CV.calibrateCameraRO(objects, imagePoints: left, imageSize: size, iFixedPoint: 4,
                                           cameraMatrix: &k, distCoeffs: &d, flags: flags, criteria: criteria)
    try checkSingle("released", released.result, k, d, released.rvecs, released.tvecs)
    try expect(released.newObjPoints, matches: "Generated/calib/releasedBoard", fit)
    k = guess
    d = distortion
    let full = try CV.calibrateCameraROExtended(objects, imagePoints: left, imageSize: size, iFixedPoint: 4,
                                               cameraMatrix: &k, distCoeffs: &d, flags: flags, criteria: criteria)
    try checkSingle("releasedExtended", full.result, k, d, full.rvecs, full.tvecs)
    try expect(full.newObjPoints, matches: "Generated/calib/releasedExtendedBoard", fit)
    try expect(full.stdDeviationsIntrinsics, matches: "Generated/calib/releasedExtendedIntrinsics", intrinsics)
    try expect(full.stdDeviationsExtrinsics, matches: "Generated/calib/releasedExtendedExtrinsics", fit)
    try expect(full.stdDeviationsObjPoints, matches: "Generated/calib/releasedExtendedObjects", fit)
    try expect(full.perViewErrors, matches: "Generated/calib/releasedExtendedErrors", fit)
    #expect(try guess.element(at: [0, 0], as: Double.self) == 289.0)
    try expect(distortion, matches: "Generated/calib/d1")
    // In OpenCV 5.1 the Schur solver rejects this combination. The C++ reference
    // above uses the alternative engine so the board can actually be released.
    #expect(throws: OpenCVError.self) {
      try CV.calibrateCameraRO(objects, imagePoints: left, imageSize: size, iFixedPoint: 4,
                               cameraMatrix: &k, distCoeffs: &d, flags: .useIntrinsicGuess)
    }
  }

  private func checkPair(_ name: String, _ rms: Double, _ r: Mat, _ t: Mat, _ e: Mat, _ f: Mat) throws {
    try expectNumbers([rms], "calib/\(name)RMS", tolerance: fit.maximum)
    try expect(r, matches: "Generated/calib/\(name)R", fit)
    // The default stereo optimizer stops at a 1e-6 relative change. Translation and
    // its cross product with R differ by up to 2.3e-6 between the two native solvers.
    let baseline = Tolerance(maximum: 3e-6, share: 1)
    try expect(t, matches: "Generated/calib/\(name)T", baseline)
    try expect(e, matches: "Generated/calib/\(name)E", baseline)
    try expect(f, matches: "Generated/calib/\(name)F", fit)
  }

  @Test func stereoCalibrationsWithDifferentOutputs() throws {
    let left = try views("left"), right = try views("right")
    let objects = try Array(repeating: input("board"), count: left.count)
    var a = try input("k1"), b = try input("k2"), da = try input("d1"), db = try input("d2")
    let simple = try CV.stereoCalibrate(objects, imagePoints1: left, imagePoints2: right, cameraMatrix1: &a,
                                        distCoeffs1: &da, cameraMatrix2: &b, distCoeffs2: &db, imageSize: size)
    try checkPair("stereo", simple.result, simple.R, simple.T, simple.E, simple.F)
    try expectViews([a, b], matches: "calib/stereoKs", 0)
    try expectViews([da, db], matches: "calib/stereoDs", 0)
    var r = Mat(), t = Mat()
    let errors = try CV.stereoCalibrate(objects, imagePoints1: left, imagePoints2: right, cameraMatrix1: &a,
                                        distCoeffs1: &da, cameraMatrix2: &b, distCoeffs2: &db, imageSize: size, R: &r, T: &t)
    try checkPair("stereoErrors", errors.result, r, t, errors.E, errors.F)
    try expectViews([a, b], matches: "calib/stereoErrorsKs", 0)
    try expectViews([da, db], matches: "calib/stereoErrorsDs", 0)
    try expect(errors.perViewErrors, matches: "Generated/calib/stereoErrorsErrors", fit)
    r = try fixture("Generated/geometry/identity")
    t = try Mat(rows: 3, cols: 1, elements: [-0.17, 0, 0])
    let extended = try CV.stereoCalibrateExtended(
      objects, imagePoints1: left, imagePoints2: right, cameraMatrix1: &a, distCoeffs1: &da,
      cameraMatrix2: &b, distCoeffs2: &db, imageSize: size, R: &r, T: &t, flags: [.fixIntrinsic, .useExtrinsicGuess])
    try checkPair("stereoExtended", extended.result, r, t, extended.E, extended.F)
    try expectViews([a, b], matches: "calib/stereoExtendedKs", 0)
    try expectViews([da, db], matches: "calib/stereoExtendedDs", 0)
    try expectViews(extended.rvecs, matches: "calib/stereoExtendedRvecs", fit.maximum)
    try expectViews(extended.tvecs, matches: "calib/stereoExtendedTvecs", fit.maximum)
    try expect(extended.perViewErrors, matches: "Generated/calib/stereoExtendedErrors", fit)
  }

  @Test func registrationWithDifferentCameraModelsAndPointCounts() throws {
    let left = try views("left")
    let objects = try Array(repeating: input("board"), count: left.count)
    let partial = try objects.map { try $0.region(rows: 0..<1, cols: 1..<18) }
    let right = try views("wideRight").map { try $0.region(rows: 0..<1, cols: 1..<18) }
    let a = try input("k1"), b = try input("k2"), da = try input("d1"), db = try input("f2")
    var r = Mat(), t = Mat()
    let base = try CV.registerCameras(
      objects, partial, imagePoints1: left, imagePoints2: right, cameraMatrix1: a, distCoeffs1: da,
      cameraModel1: .pinhole, cameraMatrix2: b, distCoeffs2: db, cameraModel2: .fisheye, R: &r, T: &t)
    try checkPair("register", base.result, r, t, base.E, base.F)
    try expect(base.perViewErrors, matches: "Generated/calib/registerErrors", fit)
    r = Mat()
    t = Mat()
    let detail = try CV.registerCamerasExtended(
      objects, partial, imagePoints1: left, imagePoints2: right, cameraMatrix1: a, distCoeffs1: da,
      cameraModel1: .pinhole, cameraMatrix2: b, distCoeffs2: db, cameraModel2: .fisheye, R: &r, T: &t)
    try checkPair("registerExtended", detail.result, r, t, detail.E, detail.F)
    try expect(detail.perViewErrors, matches: "Generated/calib/registerExtendedErrors", fit)
    try expectViews(detail.rvecs, matches: "calib/registerExtendedRvecs", fit.maximum)
    try expectViews(detail.tvecs, matches: "calib/registerExtendedTvecs", fit.maximum)
  }

  @Test func fisheyeIntrinsicAndStereoFits() throws {
    let left = try views("wideLeft"), right = try views("wideRight")
    let objects = try Array(repeating: input("board"), count: left.count)
    var a = try input("k1"), da = try input("f1")
    let single = try CV.fisheye.calibrate(
      objects, imagePoints: left, imageSize: size, K: &a, D: &da,
      flags: [.useIntrinsicGuess, .fixSkew, .recomputeExtrinsic, .fixK3, .fixK4],
      criteria: TermCriteria(type: .count, maxCount: 8, epsilon: 0))
    try checkSingle("fish", single.result, a, da, single.rvecs, single.tvecs)
    a = try input("k1")
    da = try input("f1")
    var b = try input("k2"), db = try input("f2")
    let pair = try CV.fisheye.stereoCalibrate(objects, imagePoints1: left, imagePoints2: right,
                                               K1: &a, D1: &da, K2: &b, D2: &db, imageSize: size)
    try expectNumbers([pair.result], "calib/wideRMS", tolerance: fit.maximum)
    try expect(pair.R, matches: "Generated/calib/wideR", fit)
    try expect(pair.T, matches: "Generated/calib/wideT", fit)
    try expectViews([a, b], matches: "calib/wideKs", 0)
    try expectViews([da, db], matches: "calib/wideDs", 0)
    let detail = try CV.fisheye.stereoCalibrateExtended(
      objects, imagePoints1: left, imagePoints2: right, K1: &a, D1: &da, K2: &b, D2: &db,
      imageSize: size, criteria: TermCriteria(type: .count, maxCount: 6, epsilon: 0))
    try expectNumbers([detail.result], "calib/wideExtendedRMS", tolerance: fit.maximum)
    try expect(detail.R, matches: "Generated/calib/wideExtendedR", fit)
    try expect(detail.T, matches: "Generated/calib/wideExtendedT", fit)
    try expectViews([a, b], matches: "calib/wideExtendedKs", 0)
    try expectViews([da, db], matches: "calib/wideExtendedDs", 0)
    try expectViews(detail.rvecs, matches: "calib/wideExtendedRvecs", fit.maximum)
    try expectViews(detail.tvecs, matches: "calib/wideExtendedTvecs", fit.maximum)
  }

  @Test func multiviewWithOneInvisibleFrame() throws {
    try checkMultiview(mask: input("visibility"))
  }

  @Test func multiviewRespectsTheDetectionMaskRowStride() throws {
    try checkMultiview(mask: paddedCameraRows(input("visibility")))
  }

  @Test func nativeMultiviewIgnoresTheInitialCameraPoses() throws {
    try checkMultiview(mask: input("visibility"), supplyPoses: true)
  }

  private func checkMultiview(mask: Mat, supplyPoses: Bool = false) throws {
    let observations = try [views("left"), views("right")]
    let objects = try Array(repeating: input("board"), count: observations[0].count)
    let cameras = try [input("k1"), input("k2")], distortion = try [input("d1"), input("d2")]
    let models = try input("models")
    let options: CalibrationFlags = supplyPoses ? [.useIntrinsicGuess, .useExtrinsicGuess] : .useIntrinsicGuess
    let rotations = try Array(repeating: Mat(rows: 3, cols: 1, elements: [0.5, 0.6, 0.7]), count: supplyPoses ? 2 : 0)
    let shifts = try Array(repeating: Mat(rows: 3, cols: 1, elements: [-7.0, 6, 15]), count: supplyPoses ? 2 : 0)
    var ks = cameras, ds = distortion, rs = rotations, ts = shifts
    let rms = try CV.calibrateMultiview(objects, imagePoints: observations, imageSize: [size, size], detectionMask: mask,
                                        models: models, ks: &ks, distortions: &ds, rs: &rs, ts: &ts, flags: options)
    try expectNumbers([rms], "calib/multiRMS", tolerance: fit.maximum)
    try expectViews(ks, matches: "calib/multiKs", 0)
    try expectViews(ds, matches: "calib/multiDs", 0)
    try expectViews(rs, matches: "calib/multiRs", fit.maximum)
    try expectViews(ts, matches: "calib/multiTs", fit.maximum)
    try expectViews(observations[0], matches: "calib/left", 0)
    try expectViews(observations[1], matches: "calib/right", 0)
    ks = cameras
    ds = distortion
    rs = rotations
    ts = shifts
    let flags: CalibrationFlags = [.fixK3, .zeroTangentDist]
    let perCamera = try Mat(rows: 2, cols: 1, elements: [Int32](repeating: Int32(flags.rawValue), count: 2))
    let detailed = try CV.calibrateMultiviewExtended(
      objects, imagePoints: observations, imageSize: [size, size], detectionMask: mask, models: models,
      ks: &ks, distortions: &ds, rs: &rs, ts: &ts, flagsForIntrinsics: perCamera, flags: options,
      criteria: TermCriteria(type: .count, maxCount: 7, epsilon: 0))
    try expectNumbers([detailed.result], "calib/multiExtendedRMS", tolerance: fit.maximum)
    try expectViews(ks, matches: "calib/multiExtendedKs", 0)
    try expectViews(ds, matches: "calib/multiExtendedDs", 0)
    try expectViews(rs, matches: "calib/multiExtendedRs", fit.maximum)
    try expectViews(ts, matches: "calib/multiExtendedTs", fit.maximum)
    try expect(detailed.initializationPairs, matches: "Generated/calib/pairs")
    try expectViews(detailed.rvecs0, matches: "calib/referenceR", fit.maximum)
    try expectViews(detailed.tvecs0, matches: "calib/referenceT", fit.maximum)
    try expect(detailed.perFrameErrors, matches: "Generated/calib/perFrame", fit)
    try expectViews(observations[0], matches: "calib/left", 0)
    try expectViews(observations[1], matches: "calib/right", 0)
  }

  @Test func handEyeAndRobotWorld() throws {
    let r = try views("targetR"), t = try views("targetT")
    let hand = try CV.calibrateHandEye(views("gripR"), tGripper2base: views("gripT"),
                                       rTarget2cam: r, tTarget2cam: t, method: .park)
    let robot = try CV.calibrateRobotWorldHandEye(r, tWorld2cam: t, rBase2gripper: views("baseR"),
                                                 tBase2gripper: views("baseT"))
    // The hand-eye solvers use double-precision SVD on rotation and translation systems.
    let solve = Tolerance(maximum: 1e-10, share: 1)
    try expect(hand.rCam2gripper, matches: "Generated/calib/cameraToGripR", solve)
    try expect(hand.tCam2gripper, matches: "Generated/calib/cameraToGripT", solve)
    try expect(robot.rBase2world, matches: "Generated/calib/baseToWorldR", solve)
    try expect(robot.tBase2world, matches: "Generated/calib/baseToWorldT", solve)
    try expect(robot.rGripper2cam, matches: "Generated/calib/gripToCameraR", solve)
    try expect(robot.tGripper2cam, matches: "Generated/calib/gripToCameraT", solve)
    let methods = try input("modelsAndMethods").elements(as: Double.self).map(Int.init)
    #expect(CameraModel(rawValue: methods[0]) == .fisheye)
    #expect(HandEyeCalibrationMethod(rawValue: methods[1]) == .park)
    #expect(RobotWorldHandEyeCalibrationMethod(rawValue: methods[2]) == .shah)
  }

  @Test func rejectsInvalidViewsAndPointTypes() throws {
    let board = try input("board"), left = try views("left")
    var k = Mat(), d = Mat()
    #expect(throws: OpenCVError.self) {
      try CV.calibrateCamera([board], imagePoints: left, imageSize: size, cameraMatrix: &k, distCoeffs: &d)
    }
    #expect(throws: OpenCVError.self) {
      try CV.fisheye.calibrate([board], imagePoints: [board], imageSize: size, K: &k, D: &d)
    }
    #expect(throws: OpenCVError.self) { try CV.calibrateHandEye([], tGripper2base: [], rTarget2cam: [], tTarget2cam: []) }
    var k2 = Mat(), d2 = Mat()
    let objects = Array(repeating: board, count: left.count)
    let short = Array(left.dropLast())
    #expect(throws: OpenCVError.self) {
      try CV.fisheye.stereoCalibrate(objects, imagePoints1: left, imagePoints2: short, K1: &k, D1: &d,
                                     K2: &k2, D2: &d2, imageSize: size)
    }
    var ks = [Mat](), ds = [Mat](), rs = [Mat](), ts = [Mat]()
    #expect(throws: OpenCVError.self) {
      try CV.calibrateMultiview(objects, imagePoints: [left, short], imageSize: [size, size],
                                 detectionMask: input("visibility"), models: input("models"),
                                 ks: &ks, distortions: &ds, rs: &rs, ts: &ts)
    }
    #expect(throws: OpenCVError.self) {
      try CV.calibrateMultiview([board], imagePoints: [left], imageSize: [size], detectionMask: board,
                                 models: input("models"), ks: &ks, distortions: &ds, rs: &rs, ts: &ts)
    }
  }
}
