import Testing
@testable import LegoCV

/// The generator's rules, where a mistake would compile and give a wrong result.
@Suite(.checksKeptArguments) struct RuleTests {
  @Test func declarationsThatTheHeaderParserDrops() throws {
    let input = try fixture("Generated/input")
    let kernel = try CV.getStructuringElement(.cross, ksize: Size(width: 3, height: 3))
    var params = Filter2DParams(borderType: .constant, ddepth: .float32)
    try expect(CV.filter2D(input, kernel: kernel, params: params), matches: "Generated/filterBorder")
    // OpenCV 5.1.0 has the field but accepts only zero, so the error shows that the value arrives.
    params.borderValue = Scalar(23)
    expectError(code: Code.assertion, containing: "borderValue") { _ = try CV.filter2D(input, kernel: kernel, params: params) }

    let board = try CV.aruco.CharucoBoard(size: Size(width: 3, height: 4), squareLength: 1, markerLength: 0.5,
                                          dictionary: CV.aruco.getPredefinedDictionary(.dict4x4_50))
    let nearest = try board.getNearestMarkerIdx() + board.getNearestMarkerCorners()
    try expectNumbers(nearest.flatMap { $0 }.map(Double.init), "nearestMarkers")

    let training = try Mat(rows: 4, cols: 2, elements: [Float(0), 0, 3, 4, 9, 9, -5, 2])
    let match = try #require(FlannBasedMatcher().match(Mat(rows: 1, cols: 2, elements: [Float(3), 5]),
                                                       trainDescriptors: training).first)
    try expectNumbers([Double(match.trainIdx), Double(match.distance)], "flannMatch")
    #expect(throws: OpenCVError.self) { try DISK.create("") }
    #expect(throws: OpenCVError.self) { try XFeat.create([UInt8]()) }
  }

  @Test func outputsThatTheHeadersDoNotMark() throws {
    let views = try AffineFeature.create(ORB.create(), maxTilt: 2, minTilt: 0).getViewParams()
    try expectNumbers((views.tilts + views.rolls).map(Double.init), "affineViews")

    for (sign, name) in [(1.0, "focals"), (-1.0, "focalsMirrored")] {
      let homography = try Mat(rows: 3, cols: 3, elements: [0.9, -0.1 * sign, 20, 0.2, 1.1, -35, 1e-4, 2e-4, 1])
      let focals = try CV.detail.focalsFromHomography(homography)
      try expectNumbers([focals.f0, focals.f1, focals.f0_ok ? 1 : 0, focals.f1_ok ? 1 : 0], name)
    }

    let (overlap, roi) = try CV.detail.overlapRoi(Point(x: 3, y: 4), Point(x: 10, y: -2),
                                                  sz1: Size(width: 20, height: 30), sz2: Size(width: 40, height: 25))
    try expectNumbers([overlap ? 1 : 0] + [roi.x, roi.y, roi.width, roi.height].map(Double.init), "overlapRoi")
  }
}
