import LegoCV
import Testing

@Suite(.checksKeptArguments) struct StereoTests {
  private func rect(_ value: Rect) -> [Int] { [value.x, value.y, value.width, value.height] }

  @Test func blockMatching() throws {
    try expectNumbers([Double(StereoBM.PreFilterType.xSobel.rawValue), Double(StereoSGBM.Mode.sgbm3Way.rawValue)],
                      "stereo/filters")
    let bm = try StereoBM.create()
    let defaults = try [bm.getNumDisparities(), bm.getBlockSize(), bm.getPreFilterType().rawValue, bm.getPreFilterCap()]
    try expectNumbers(defaults.map(Double.init), "stereo/bmDefaults")
    try bm.setMinDisparity(1)
    try bm.setNumDisparities(16)
    try bm.setBlockSize(7)
    try bm.setSpeckleWindowSize(3)
    try bm.setSpeckleRange(2)
    try bm.setDisp12MaxDiff(1)
    try bm.setPreFilterType(.normalizedResponse)
    try bm.setPreFilterSize(9)
    try bm.setPreFilterCap(27)
    try bm.setTextureThreshold(4)
    try bm.setUniquenessRatio(6)
    // OpenCV 5.1 accepts this setting but the getter always returns zero.
    try bm.setSmallerBlockSize(5)
    try bm.setROI1(Rect(x: 1, y: 2, width: 52, height: 20))
    try bm.setROI2(Rect(x: 2, y: 1, width: 53, height: 21))
    let a = try bm.getROI1(), b = try bm.getROI2()
    let roi = try CV.getValidDisparityROI(a, b, minDisparity: 1, numberOfDisparities: 16, blockSize: 7)
    var settings = try [
      bm.getMinDisparity(), bm.getNumDisparities(), bm.getBlockSize(), bm.getSpeckleWindowSize(),
      bm.getSpeckleRange(), bm.getDisp12MaxDiff(), bm.getPreFilterType().rawValue, bm.getPreFilterSize(),
      bm.getPreFilterCap(), bm.getTextureThreshold(), bm.getUniquenessRatio(), bm.getSmallerBlockSize()
    ]
    settings += rect(a) + rect(b) + rect(roi)
    settings += [StereoMatcher.Disparity.shift.rawValue, StereoMatcher.Disparity.scale.rawValue]
    try expectNumbers(settings.map(Double.init), "stereo/bmSettings")
    #expect(StereoMatcher.Disparity(rawValue: 16) == .scale)
    let left = try fixture("Generated/stereo/left"), right = try fixture("Generated/stereo/right")
    let disparity = try bm.compute(left, right: right)
    try expect(disparity, matches: "Generated/stereo/bm")
    var reused = try Mat(rows: left.rows, cols: left.cols,
                         elements: [Int16](repeating: 32767, count: left.elementCount))
    try bm.compute(left, right: right, into: &reused)
    try expect(reused, matches: "Generated/stereo/bm")
  }

  @Test func semiGlobalMatchingAndReusingOutput() throws {
    let matcher = try StereoSGBM.create(minDisparity: 0, numDisparities: 16, blockSize: 3, P1: 10, P2: 40,
                                       disp12MaxDiff: 2, preFilterCap: 11, uniquenessRatio: 5, speckleRange: 2)
    let initial = try [
      matcher.getMinDisparity(), matcher.getNumDisparities(), matcher.getBlockSize(), matcher.getP1(), matcher.getP2(),
      matcher.getDisp12MaxDiff(), matcher.getPreFilterCap(), matcher.getUniquenessRatio(), matcher.getSpeckleWindowSize(),
      matcher.getSpeckleRange(), matcher.getMode().rawValue
    ]
    try expectNumbers(initial.map(Double.init), "stereo/sgbmInitial")
    try matcher.setP1(24)
    try matcher.setP2(96)
    try matcher.setPreFilterCap(31)
    try matcher.setUniquenessRatio(7)
    try matcher.setMode(.hh)
    let settings = try [matcher.getP1(), matcher.getP2(), matcher.getPreFilterCap(), matcher.getUniquenessRatio(),
                        matcher.getMode().rawValue]
    try expectNumbers(settings.map(Double.init), "stereo/sgbmSettings")
    let left = try fixture("Generated/stereo/left"), right = try fixture("Generated/stereo/right")
    var dst = left
    try matcher.compute(left, right: right, into: &dst)
    try expect(dst, matches: "Generated/stereo/sgbm")
    try expect(left, matches: "Generated/stereo/left")
  }

  @Test func speckleWorkspaceInitializesNewStorageAndPreservesReusedBytes() throws {
    let input = try Mat(rows: 6, cols: 8, elements: (0..<48).map { Int16($0 * 2) })
    let allocated = try fixture("Generated/stereo/newWorkspace")
    let filled = try Mat(shape: allocated.shape, elements: [UInt8](repeating: 90, count: allocated.elementCount))
    for (buf, reference) in [(Mat(), "newWorkspace"), (try Mat(rows: 1, cols: 5), "newWorkspace"),
                             (filled, "reusedWorkspace")] {
      var workspace = buf, disparity = input
      try CV.filterSpeckles(&disparity, newVal: -16, maxSpeckleSize: 1, maxDiff: 0, buf: &workspace)
      try expect(disparity, matches: "Generated/stereo/isolatedFiltered")
      try expect(workspace, matches: "Generated/stereo/\(reference)")
    }
    #expect(try filled.elements(as: UInt8.self).allSatisfy { $0 == 90 })
  }

  @Test func specklesConflictingMatchesAndReprojection() throws {
    let input = try fixture("Generated/stereo/speckled")
    var first = input, second = input
    try CV.filterSpeckles(&first, newVal: -16, maxSpeckleSize: 2, maxDiff: 2)
    try expect(first, matches: "Generated/stereo/clean")
    // Zero-fill the whole workspace so untouched bytes also have a defined reference.
    var scratch = try Mat(rows: 1, cols: 192)
    try CV.filterSpeckles(&second, newVal: -16, maxSpeckleSize: 2, maxDiff: 2, buf: &scratch)
    try expect(second, matches: "Generated/stereo/cleanWithBuffer")
    try expect(scratch, matches: "Generated/stereo/scratch")
    try expect(input, matches: "Generated/stereo/speckled")
    var conflict = try Mat(rows: 1, cols: 10, elements: [Int16(0), 0, 0, 0, 16, 16, 16, 48, 16, 16])
    let costs = try Mat(rows: 1, cols: 10, elements: [Int32(0), 0, 0, 0, 4, 9, 2, 1, 5, 6])
    try CV.validateDisparity(&conflict, cost: costs, minDisparity: 0, numberOfDisparities: 4)
    try expect(conflict, matches: "Generated/stereo/validated")
    let disparity = try Mat(rows: 2, cols: 3, elements: [Float(-1), 1.5, 2, 3.25, 4, 5])
    let q = try Mat(rows: 4, cols: 4, elements: [1.0, 0, 0, -2, 0, 1, 0, -3, 0, 0, 0, 60, 0, 0, 4, 0])
    let points = try CV.reprojectImageTo3D(disparity, Q: q, handleMissingValues: true, ddepth: .float32)
    try expect(points, matches: "Generated/stereo/reprojected")
  }

  @Test(arguments: CameraRows.allCases)
  func rectifyingTwoDifferentCameras(_ rows: CameraRows) throws {
    let k1 = try rows.input(Mat(rows: 3, cols: 3, elements: [145.0, 0, 79, 0, 153, 55, 0, 0, 1]))
    let k2 = try rows.input(Mat(rows: 3, cols: 3, elements: [155.0, 0, 82, 0, 149, 63, 0, 0, 1]))
    let d1 = try rows.input(Mat(rows: 4, cols: 1, elements: [-0.03, 0.002, 0.0007, -0.0002]))
    let d2 = try rows.input(Mat(rows: 4, cols: 1, elements: [-0.01, 0.003, -0.0003, 0.0004]))
    let r = try rows.input(Mat(rows: 3, cols: 1, elements: [0.01, -0.03, 0.002]))
    let t = try rows.input(Mat(rows: 3, cols: 1, elements: [-0.25, 0.003, -0.012]))
    let size = Size(width: 160, height: 120)
    let pin = try CV.stereoRectify(k1, distCoeffs1: d1, cameraMatrix2: k2, distCoeffs2: d2, imageSize: size,
                                    R: r, T: t, alpha: 0.35, newImageSize: Size(width: 144, height: 116))
    try expectNumbers((rect(pin.validPixROI1) + rect(pin.validPixROI2)).map(Double.init), "stereo/rects")
    let fish = try CV.fisheye.stereoRectify(k1, D1: d1, K2: k2, D2: d2, imageSize: size, R: r, tvec: t,
                                             flags: [], newImageSize: Size(width: 172, height: 124),
                                             balance: 0.4, fovScale: 1.1)
    for (name, pinhole, fisheye) in [
      ("R1", pin.R1, fish.R1), ("R2", pin.R2, fish.R2), ("P1", pin.P1, fish.P1),
      ("P2", pin.P2, fish.P2), ("Q", pin.Q, fish.Q)
    ] {
      // Pinhole rectification projects the image corners through float intermediates.
      // Fisheye uses doubles throughout, with rounding in trigonometric functions.
      try expect(pinhole, matches: "Generated/stereo/pinhole\(name)", Tolerance(maximum: 3e-5, share: 1))
      try expect(fisheye, matches: "Generated/stereo/fisheye\(name)", Tolerance(maximum: 1e-9, share: 1))
    }
  }

  @Test(arguments: CameraRows.allCases)
  func rectificationFromCorrespondences(_ rows: CameraRows) throws {
    let a = try rows.input(Mat(rows: 6, cols: 2, elements: [Float(12), 22, 38, 48, 72, 10, 120, 71, 133, 16, 60, 94]))
    let b = try rows.input(Mat(rows: 6, cols: 2, elements: [Float(9), 24, 30, 50, 67, 12, 118, 73, 127, 18, 56, 96]))
    let f = try rows.input(Mat(rows: 3, cols: 3, elements: [0.0, 0, 0, 0, 0, 1, 0, -1, -2]))
    let h = try CV.stereoRectifyUncalibrated(a, b, F: f, imgSize: Size(width: 160, height: 120))
    try expectNumbers([h.result ? 1 : 0], "stereo/uncalibrated")
    // SVD and the least-squares fit can round differently across LAPACK backends.
    let fit = Tolerance(maximum: 1e-9, share: 1)
    try expect(h.H1, matches: "Generated/stereo/H1", fit)
    try expect(h.H2, matches: "Generated/stereo/H2", fit)
  }

  @Test func rejectsInvalidPairsAndDisparities() throws {
    let left = try fixture("Generated/stereo/left")
    let right = try Mat(rows: 24, cols: 55)
    #expect(throws: OpenCVError.self) { try StereoBM.create(numDisparities: 16).compute(left, right: right) }
    #expect(throws: OpenCVError.self) { try StereoSGBM.create().compute(left, right: right) }
    var floating = try Mat(rows: 2, cols: 3, depth: .float32)
    #expect(throws: OpenCVError.self) { try CV.filterSpeckles(&floating, newVal: 0, maxSpeckleSize: 3, maxDiff: 1) }
    #expect(throws: OpenCVError.self) {
      try CV.validateDisparity(&floating, cost: right, minDisparity: 0, numberOfDisparities: 16)
    }
    #expect(throws: OpenCVError.self) { try CV.reprojectImageTo3D(left, Q: right) }
  }
}
