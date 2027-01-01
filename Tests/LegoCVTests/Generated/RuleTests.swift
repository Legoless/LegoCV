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
    #expect(throws: CVError.self) { try DISK.create("") }
    #expect(throws: CVError.self) { try XFeat.create([UInt8]()) }
  }
}
