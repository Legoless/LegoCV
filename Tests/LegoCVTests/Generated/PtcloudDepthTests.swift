import LegoCV
import Testing

/// Depth, normal and raycast outputs use NaN for missing measurements. The
/// validity mask must match at every coordinate, including all padding channels.
func expectDepth(
  _ result: Mat, _ name: String, tolerance: Double, sourceLocation: SourceLocation = #_sourceLocation
) throws {
  let reference = try fixture("Generated/ptcloud/\(name)")
  try #require(result.shape == reference.shape && result.depth == reference.depth &&
               result.channels == reference.channels, "\(name) layout", sourceLocation: sourceLocation)
  let actual = try doubles(result), expected = try doubles(reference)
  let errors = zip(actual, expected).map { a, b in a.isNaN && b.isNaN ? 0 : abs(a - b) }
  #expect(errors.allSatisfy { $0 <= tolerance },
          "\(name) differs in \(errors.filter { !($0 <= tolerance) }.count) channels, maximum \(errors.max() ?? 0)",
          sourceLocation: sourceLocation)
}

@Suite(.checksKeptArguments) struct PtcloudDepthTests {
  private func input(_ name: String) throws -> Mat { try fixture("Generated/ptcloud/\(name)") }

  @Test func denseSparseAndRegisteredDepth() throws {
    let k = try input("depthK"), depth = try input("depth"), mask = try input("depthMask")
    let motion = try input("motion")
    let aligned = try CV.registerDepth(k, registeredCameraMatrix: input("otherK"), registeredDistCoeffs: Mat(),
                                        rt: motion, unregisteredDepth: depth,
                                        outputImagePlaneSize: Size(width: 11, height: 9), depthDilation: true)
    try expect(aligned, matches: "Generated/ptcloud/registered")
    let scaled = try CV.rescaleDepth(depth, type: .float64, depthFactor: 500)
    try expectDepth(scaled, "scaled", tolerance: 0)
    // Projection and frame warping multiply a depth by single-precision camera rays.
    let rounding = 5e-7
    try expectDepth(CV.depthTo3d(depth, K: k), "dense", tolerance: rounding)
    try expectDepth(CV.depthTo3d(depth, K: k, mask: mask), "selected", tolerance: rounding)
    try expectDepth(CV.depthTo3dSparse(depth, inK: k, inPoints: input("samples")), "sparse", tolerance: rounding)
    let warped = try CV.warpFrame(scaled, image: input("depthImage"), mask: mask, rt: motion, cameraMatrix: k)
    try expectDepth(warped.warpedDepth, "warpedDepth", tolerance: rounding)
    try expect(warped.warpedImage, matches: "Generated/ptcloud/warpedImage")
    try expect(warped.warpedMask, matches: "Generated/ptcloud/warpedMask")
  }

  @Test func depthOnlyWarpReturnsNoColorImage() throws {
    let depth = try input("scaled"), k = try input("depthK"), motion = try input("motion")
    let fresh = try CV.warpFrame(depth, image: Mat(), mask: Mat(), rt: motion, cameraMatrix: k)
    var warped = Mat(), color = try input("depthImage"), mask = Mat()
    try CV.warpFrame(depth, image: Mat(), mask: Mat(), rt: motion, cameraMatrix: k,
                     into: &warped, warpedImage: &color, warpedMask: &mask)
    for (z, image, valid) in [(fresh.warpedDepth, fresh.warpedImage, fresh.warpedMask), (warped, color, mask)] {
      #expect(image.isEmpty)
      // The projection stores its z-buffer in Float before converting back to Double.
      try expectDepth(z, "depthOnlyWarp", tolerance: 5e-7)
      try expect(valid, matches: "Generated/ptcloud/depthOnlyMask")
    }
  }

  @Test func sparseCoordinatesCanHavePaddedRows() throws {
    let points = try paddedCameraRows(input("samples").reshaped(to: [2, 2]))
    let depth = try input("depth"), k = try input("depthK")
    // The projected coordinates are products of single-precision camera rays and depth.
    try expectDepth(CV.depthTo3dSparse(depth, inK: k, inPoints: points), "sparseGrid", tolerance: 5e-7)
    let outside = try Mat(rows: 2, cols: 1, channels: 2, elements: [Float(0), 0, 4, 8])
    let padded = try paddedCameraRows(outside)
    #expect(throws: OpenCVError.self) { try CV.depthTo3dSparse(depth, inK: k, inPoints: padded) }
  }

  @Test func sparseBoundsUseTheCoordinatePrecisionOfTheNativeSampler() throws {
    let depth = try paddedCameraRows(input("depth"))
    // This rounds up to width in Float, the type OpenCV uses before indexing.
    let edge = try Mat(rows: 1, cols: 1, channels: 2, elements: [Double(depth.cols).nextDown, 0])
    #expect(throws: OpenCVError.self) { try CV.depthTo3dSparse(depth, inK: input("depthK"), inPoints: edge) }
  }

  @Test func cachedNormalsAndTwoPlanes() throws {
    let computer = try RgbdNormals.create(4, cols: 6, depth: .float32, K: input("otherK"),
                                          diffThreshold: 25, method: .crossProduct)
    try computer.setRows(8)
    try computer.setCols(10)
    try computer.setWindowSize(3)
    var camera = try input("depthK")
    try computer.setK(camera)
    try camera.setElement(Float(50), at: [0, 0])
    try computer.cache()
    let normals = try computer.apply(input("dense"))
    // Cross products and vector normalization use Float. Border pixels have no forward neighbor.
    try expectDepth(normals, "surfaceNormals", tolerance: 2e-6)
    #expect(normals.channels == 4)
    #expect(throws: OpenCVError.self) {
      try computer.apply(Mat(rows: 8, cols: 10, depth: .float32, channels: 3))
    }
    var reused = try Mat(rows: 8, cols: 10, channels: 4, elements: [Float](repeating: 77, count: 320))
    try computer.apply(input("dense"), into: &reused)
    try expectDepth(reused, "surfaceNormals", tolerance: 2e-6)
    try expect(computer.getK(), matches: "Generated/ptcloud/normalK")
    let settings = try [computer.getRows(), computer.getCols(), computer.getWindowSize(),
                        computer.getDepth() == .float32 ? 1 : 0, computer.getMethod().rawValue,
                        RgbdPlaneMethod.default.rawValue]
    try expectNumbers(settings.map(Double.init), "ptcloud/normalSettings")
    #expect(RgbdPlaneMethod(rawValue: settings[5]) == .default)
    try CV.setRNGSeed(81)
    let planes = try CV.findPlanes(input("sections"), normals: input("perpendicular"),
                                   blockSize: 4, minSize: 16, threshold: 0.005)
    try expect(planes.mask, matches: "Generated/ptcloud/planeMask")
    // The fitted plane coefficients include sums of single-precision second moments.
    try expect(planes.planeCoefficients, matches: "Generated/ptcloud/planeCoefficients",
               Tolerance(maximum: 3e-5, share: 1))
  }

  private func settings() throws -> OdometrySettings {
    let s = try OdometrySettings()
    try s.setCameraMatrix(input("trackingK"))
    try s.setIterCounts([5, 3])
    try s.setMinDepth(0.1)
    try s.setMaxDepth(3.5)
    try s.setMaxDepthDiff(0.12)
    try s.setMaxPointsPart(1)
    try s.setSobelSize(3)
    try s.setSobelScale(0.125)
    try s.setNormalWinSize(3)
    try s.setNormalDiffThreshold(25)
    try s.setNormalMethod(.crossProduct)
    try s.setAngleThreshold(0.4)
    try s.setMaxTranslation(0.2)
    try s.setMaxRotation(12)
    try s.setMinGradientMagnitude(7)
    try s.setMinGradientMagnitudes([5.25, 8.5])
    return s
  }

  @Test func trackingSettingsRoundTripAndVectorLengths() throws {
    let s = try settings()
    try expect(s.getCameraMatrix(), matches: "Generated/ptcloud/trackingCamera")
    try expectNumbers(s.getIterCounts().map(Double.init), "ptcloud/counts")
    try expectNumbers(s.getMinGradientMagnitudes().map(Double.init), "ptcloud/gradients")
    let a = try [s.getMinDepth(), s.getMaxDepth(), s.getMaxDepthDiff(), s.getMaxPointsPart()].map(Double.init)
    let b = try [Double(s.getSobelSize()), s.getSobelScale(), Double(s.getNormalWinSize()),
                 Double(s.getNormalDiffThreshold()), Double(s.getNormalMethod().rawValue)]
    let c = try [s.getAngleThreshold(), s.getMaxTranslation(), s.getMaxRotation(), s.getMinGradientMagnitude()]
    try expectNumbers(a + b + c.map(Double.init), "ptcloud/trackingSettings")
    #expect(throws: OpenCVError.self) { try s.setIterCounts([Int.max]) }
  }

  @Test func framePreparationAndTracking() throws {
    let depth = try input("trackingDepth"), target = try input("targetDepth"), image = try input("trackingImage")
    let s = try settings()
    try CV.setRNGSeed(142)
    let defaults = try Odometry(), color = try Odometry(otype: .rgb)
    let depthOnly = try Odometry(otype: .depth, settings: s, algtype: .common)
    let both = try Odometry(otype: .rgbDepth, settings: s, algtype: .common)
    let empty = try both.getNormalsComputer() == nil
    let frame = try OdometryFrame(depth: depth, image: image, mask: input("trackingMask"))
    try both.prepareFrame(frame)
    try expect(frame.getImage(), matches: "Generated/ptcloud/frameImage")
    try expect(frame.getGrayImage(), matches: "Generated/ptcloud/gray")
    try expect(frame.getDepth(), matches: "Generated/ptcloud/frameDepth")
    try expect(frame.getProcessedDepth(), matches: "Generated/ptcloud/processed")
    try expect(frame.getMask(), matches: "Generated/ptcloud/frameMask")
    // Cross products, normalization and pyramid filtering round in single precision.
    try expectDepth(frame.getNormals(), "frameNormals", tolerance: 2e-6)
    try expect(frame.getPyramidAt(.depth, level: 1), matches: "Generated/ptcloud/pyramid",
               Tolerance(maximum: 5e-7, share: 1))
    let computer = try #require(try both.getNormalsComputer())
    let state = try [defaults.getNormalsComputer() == nil ? 1 : 0, color.getNormalsComputer() == nil ? 1 : 0,
                     empty ? 1 : 0, frame.getPyramidLevels(), computer.getRows(), computer.getCols(),
                     computer.getMethod().rawValue, OdometryType.rgbDepth.rawValue, OdometryAlgoType.common.rawValue,
                     OdometryFramePyramidType.depth.rawValue]
    try expectNumbers(state.map(Double.init), "ptcloud/trackingState")
    #expect(OdometryType(rawValue: state[7]) == .rgbDepth)
    #expect(OdometryAlgoType(rawValue: state[8]) == .common)
    #expect(OdometryFramePyramidType(rawValue: state[9]) == .depth)
    let kinds: [OdometryFramePyramidType] = [.gradientX, .gradientY, .textureMask, .normals, .normalMask]
    let raw = try input("pyramidKinds").elements(as: Double.self).map(Int.init)
    #expect(kinds.map(\.rawValue) == Array(raw.dropLast()))
    #expect(OdometryFramePyramidType(rawValue: raw[5]) == .other(raw[5]))
    #expect(throws: OpenCVError.self) { try frame.getPyramidAt(.other(raw[5]), level: 0) }

    let src = try OdometryFrame(depth: depth, image: image), dst = try OdometryFrame(depth: target, image: image)
    try both.prepareFrames(src, dstFrame: dst)
    let frames = try both.compute(src, dstFrame: dst)
    let icp = try depthOnly.compute(depth, dstDepth: target)
    let rgbd = try both.compute(depth, srcRGB: image, dstDepth: target, dstRGB: image)
    // Both algorithms accumulate Float image gradients and solve over two pyramid levels.
    let pose = Tolerance(maximum: 2e-6, share: 1)
    try expect(frames.rt, matches: "Generated/ptcloud/frameTransform", pose)
    try expect(icp.rt, matches: "Generated/ptcloud/icpTransform", pose)
    try expect(rgbd.rt, matches: "Generated/ptcloud/rgbdTransform", pose)
    try expectNumbers([frames.result, icp.result, rgbd.result].map { $0 ? 1 : 0 }, "ptcloud/computed")
  }

  @Test func invalidDepthTypesSamplingBoundsAndFrameState() throws {
    let k = try input("depthK"), depth = try input("depth")
    let wrong = try Mat(rows: 2, cols: 3)
    #expect(throws: OpenCVError.self) { try CV.rescaleDepth(wrong, type: .float32) }
    #expect(throws: OpenCVError.self) { try CV.depthTo3d(depth, K: k, mask: wrong) }
    let offScreen = try Mat(rows: 1, cols: 1, channels: 2, elements: [Float(10), 3])
    #expect(throws: OpenCVError.self) { try CV.depthTo3dSparse(depth, inK: k, inPoints: offScreen) }
    #expect(throws: OpenCVError.self) { try CV.warpFrame(depth, image: wrong, mask: Mat(), rt: input("motion"), cameraMatrix: k) }
    #expect(throws: OpenCVError.self) { try RgbdNormals.create(8, cols: 10, depth: .uint8, K: k) }
    let computer = try RgbdNormals.create(4, cols: 6, depth: .float32, K: k)
    #expect(throws: OpenCVError.self) { try computer.apply(input("dense")) }
    #expect(throws: OpenCVError.self) { try computer.setK(wrong) }
    #expect(throws: OpenCVError.self) { try CV.findPlanes(input("sections"), normals: Mat(), blockSize: 0) }
    #expect(throws: OpenCVError.self) { try OdometrySettings().setCameraMatrix(wrong) }
    let unprepared = try OdometryFrame(depth: depth)
    #expect(throws: OpenCVError.self) { try Odometry().compute(unprepared, dstFrame: unprepared) }
  }
}
