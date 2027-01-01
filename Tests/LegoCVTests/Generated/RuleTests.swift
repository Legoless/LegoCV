import Foundation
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

  @Test func codesWithASwiftType() throws {
    let input = try fixture("Generated/input")
    let polar = try CV.warpPolar(input, dsize: Size(width: 16, height: 16), center: Point2f(x: 8, y: 8), maxRadius: 20,
                                 flags: [.nearest, .warpPolarLog, .warpInverseMap])
    try expect(polar, matches: "Generated/warpPolarLog")
    try expect(CV.demosaicing(input, code: .bayerGb2bgr), matches: "Generated/demosaicing")

    let orb = try ORB.create()
    #expect(try orb.descriptorType() == .uint8)
    #expect(try orb.defaultNorm() == .hamming)
    let sift = try SIFT.create(0, nOctaveLayers: 3, contrastThreshold: 0.04, edgeThreshold: 10, sigma: 1.6,
                               descriptorType: .uint8)
    #expect(try sift.descriptorType() == .uint8)
    #expect(try CV.aruco.DetectorParameters().cornerRefinementMethod == .none)

    let network = try CV.dnn.readNetFromONNX(buffer: fixture("Generated/network").elements())
    try network.setPreferableBackend(.opencv)
    try network.setPreferableTarget(.cpu)
    let cost = try network.getFLOPS([MatShape([1, 3])], netInputTypes: [MatType(.float32)])
    try expectNumbers([Double(cost)], "networkCost")
    for type in [MatType(.uint8), MatType(.float32, channels: 2)] {
      #expect(throws: OpenCVError.self) { try network.getFLOPS([MatShape([1, 3])], netInputTypes: [type]) }
    }
    try network.setInput(Mat(rows: 1, cols: 3, elements: [Float(1), 2, 3]))
    try expect(network.forward(), matches: "Generated/networkOutput")
  }

  @Test func outputsThatTheHeadersDoNotMark() throws {
    let views = try AffineFeature.create(ORB.create(), maxTilt: 2, minTilt: 0).getViewParams()
    try expectNumbers((views.tilts + views.rolls).map(Double.init), "affineViews")

    for (sign, name) in [(1.0, "focals"), (-1.0, "focalsMirrored")] {
      let homography = try Mat(rows: 3, cols: 3, elements: [0.9, -0.1 * sign, 20, 0.2, 1.1, -35, 1e-4, 2e-4, 1])
      let focals = try CV.detail.focalsFromHomography(homography)
      try expectNumbers([focals.f0, focals.f1, focals.f0Ok ? 1 : 0, focals.f1Ok ? 1 : 0], name)
    }

    let (overlap, roi) = try CV.detail.overlapRoi(Point(x: 3, y: 4), Point(x: 10, y: -2),
                                                  sz1: Size(width: 20, height: 30), sz2: Size(width: 40, height: 25))
    try expectNumbers([overlap ? 1 : 0] + [roi.x, roi.y, roi.width, roi.height].map(Double.init), "overlapRoi")
  }

  /// Calls the `into:` form with a destination that has content, one that other values share, one
  /// that doesn't fit, and an empty one, which is also how the returning form starts.
  private func expectKept(
    _ name: String, _ destination: Mat, _ call: (inout Mat) throws(OpenCVError) -> Void,
    returning: () throws(OpenCVError) -> Mat
  ) throws {
    let before = try destination.copy()
    var exclusive = try destination.copy()
    try call(&exclusive)
    try expect(exclusive, matches: "Generated/kept/" + name)
    var shared = destination
    try call(&shared)
    try expect(shared, matches: "Generated/kept/" + name)
    #expect(try doubles(destination) == doubles(before), "\(name) changed another value")
    var other = try Mat(rows: 3, cols: 5, elements: [Int32](repeating: 9, count: 15))
    try call(&other)
    try expect(other, matches: "Generated/fresh/" + name)
    // The allocator often returns the pixels of the last matrix. They must not show up again.
    for _ in 0..<4 {
      do { _ = try destination.copy() }
      try expect(returning(), matches: "Generated/fresh/" + name)
    }
  }

  @Test func outputsKeepWhatOpenCVDoesNotWrite() throws {
    let input = try fixture("Generated/input")
    let other = try CV.rotate(input, rotateCode: .rotate180)
    let mask = try CV.compare(input, Scalar(120), cmpop: .gt)
    let filled = try Mat(rows: 16, cols: 16, elements: [UInt8](repeating: 77, count: 256))
    try expectKept("copyTo", filled) { d throws(OpenCVError) in try CV.copyTo(input, mask: mask, into: &d) }
      returning: { () throws(OpenCVError) in try CV.copyTo(input, mask: mask) }
    try expectKept("add", filled) { d throws(OpenCVError) in try CV.add(input, other, mask: mask, into: &d) }
      returning: { () throws(OpenCVError) in try CV.add(input, other, mask: mask) }
    try expectKept("subtract", filled) { d throws(OpenCVError) in try CV.subtract(input, other, mask: mask, into: &d) }
      returning: { () throws(OpenCVError) in try CV.subtract(input, other, mask: mask) }
    try expectKept("bitwiseAnd", filled) { d throws(OpenCVError) in
      try CV.bitwise_and(input, other, mask: mask, into: &d)
    } returning: { () throws(OpenCVError) in try CV.bitwise_and(input, other, mask: mask) }
    try expectKept("bitwiseOr", filled) { d throws(OpenCVError) in
      try CV.bitwise_or(input, other, mask: mask, into: &d)
    } returning: { () throws(OpenCVError) in try CV.bitwise_or(input, other, mask: mask) }
    try expectKept("bitwiseXor", filled) { d throws(OpenCVError) in
      try CV.bitwise_xor(input, other, mask: mask, into: &d)
    } returning: { () throws(OpenCVError) in try CV.bitwise_xor(input, other, mask: mask) }
    try expectKept("bitwiseNot", filled) { d throws(OpenCVError) in try CV.bitwise_not(input, mask: mask, into: &d) }
      returning: { () throws(OpenCVError) in try CV.bitwise_not(input, mask: mask) }
    try expectKept("normalize", filled) { d throws(OpenCVError) in
      try CV.normalize(input, alpha: 10, beta: 200, normType: .minmax, mask: mask, into: &d)
    } returning: { () throws(OpenCVError) in
      try CV.normalize(input, alpha: 10, beta: 200, normType: .minmax, mask: mask)
    }
  }

  @Test func transparentBordersKeepTheDestination() throws {
    let input = try fixture("Generated/input"), size = Size(width: 16, height: 16)
    let filled = try Mat(rows: 16, cols: 16, elements: [UInt8](repeating: 77, count: 256))
    let affine = try Mat(rows: 2, cols: 3, elements: [1.0, 0, 4, 0, 1, -3])
    let perspective = try Mat(rows: 3, cols: 3, elements: [1.0, 0, 4, 0, 1, -3, 0, 0, 1])
    let x = try Mat(rows: 16, cols: 16, elements: (0..<256).map { Float($0 % 16 - 4) })
    let y = try Mat(rows: 16, cols: 16, elements: (0..<256).map { Float($0 / 16 + 3) })
    try expectKept("warpAffine", filled) { d throws(OpenCVError) in
      try CV.warpAffine(input, M: affine, dsize: size, flags: .nearest, borderMode: .transparent, into: &d)
    } returning: { () throws(OpenCVError) in
      try CV.warpAffine(input, M: affine, dsize: size, flags: .nearest, borderMode: .transparent)
    }
    try expectKept("warpPerspective", filled) { d throws(OpenCVError) in
      try CV.warpPerspective(input, M: perspective, dsize: size, flags: .nearest, borderMode: .transparent, into: &d)
    } returning: { () throws(OpenCVError) in
      try CV.warpPerspective(input, M: perspective, dsize: size, flags: .nearest, borderMode: .transparent)
    }
    try expectKept("remap", filled) { d throws(OpenCVError) in
      try CV.remap(input, map1: x, map2: y, interpolation: .nearest, borderMode: .transparent, into: &d)
    } returning: { () throws(OpenCVError) in
      try CV.remap(input, map1: x, map2: y, interpolation: .nearest, borderMode: .transparent)
    }
    let center = Point2f(x: 8, y: 8)
    try expectKept("warpPolar", filled) { d throws(OpenCVError) in
      try CV.warpPolar(input, dsize: size, center: center, maxRadius: 20, flags: .nearest, into: &d)
    } returning: { () throws(OpenCVError) in
      try CV.warpPolar(input, dsize: size, center: center, maxRadius: 20, flags: .nearest)
    }

    let K = try Mat(rows: 3, cols: 3, elements: [Float(20), 0, 8, 0, 20, 8, 0, 0, 1])
    let (c, s) = (Foundation.cos(Float(0.3)), Foundation.sin(Float(0.3)))
    let R = try Mat(rows: 3, cols: 3, elements: [c, -s, 0, s, c, 0, 0, 0, 1])
    let warper = try PyRotationWarper(type: "plane", scale: 20)
    let warped = try fixture("Generated/fresh/rotationWarper")
    let canvas = try Mat(rows: warped.rows, cols: warped.cols,
                         elements: [UInt8](repeating: 77, count: warped.rows * warped.cols))
    try expectKept("rotationWarper", canvas) { d throws(OpenCVError) in
      _ = try warper.warp(input, K: K, R: R, interpMode: .nearest, borderMode: .transparent, into: &d)
    } returning: { () throws(OpenCVError) in
      try warper.warp(input, K: K, R: R, interpMode: .nearest, borderMode: .transparent).dst
    }
    let flat = try warper.warp(input, K: K, R: R, interpMode: .nearest, borderMode: .constant).dst
    try expectKept("rotationWarperBackward", filled) { d throws(OpenCVError) in
      try warper.warpBackward(flat, K: K, R: R, interpMode: .nearest, borderMode: .transparent, dstSize: size, into: &d)
    } returning: { () throws(OpenCVError) in
      try warper.warpBackward(flat, K: K, R: R, interpMode: .nearest, borderMode: .transparent, dstSize: size)
    }
  }

  @Test func resultsAccumulate() throws {
    let input = try fixture("Generated/input")
    let counts = try Mat(rows: 8, cols: 1, elements: [Float](repeating: 100, count: 8))
    try expectKept("histogram", counts) { d throws(OpenCVError) in
      try CV.calcHist([input], channels: [0], mask: Mat(), histSize: [8], ranges: [0, 256], accumulate: true, into: &d)
    } returning: { () throws(OpenCVError) in
      try CV.calcHist([input], channels: [0], mask: Mat(), histSize: [8], ranges: [0, 256], accumulate: true)
    }

    let query = try Mat(rows: 2, cols: 2, elements: [Float(0), 0, 5, 5])
    let train = try Mat(rows: 2, cols: 2, elements: [Float(1), 0, 9, 9])
    var distances = try Mat(rows: 2, cols: 2, elements: [Float(0.5), 3, 1, 2])
    var indices = try Mat(rows: 2, cols: 2, elements: [Int32(3), 4, 5, 6])
    try CV.batchDistance(query, train, dtype: .float32, K: 2, update: 10, into: &distances, nidx: &indices)
    try expect(distances, matches: "Generated/kept/distances")
    try expect(indices, matches: "Generated/kept/indices")
    let fresh = try CV.batchDistance(query, train, dtype: .float32, K: 2, update: 10)
    try expect(fresh.dist, matches: "Generated/fresh/distances")
    try expect(fresh.nidx, matches: "Generated/fresh/indices")
  }

  /// A network keeps its parameters. Later writes to the matrix in Swift must not reach it.
  @Test func networkParametersAreCopied() throws {
    let network = try CV.dnn.readNetFromONNX(buffer: fixture("Generated/network").elements())
    let input = try Mat(rows: 1, cols: 3, elements: [Float(1), 2, 3])
    for set in [{ try network.setParam(0, numParam: 0, blob: $0) }, { try network.setParam("gemm", numParam: 0, blob: $0) }]
      as [(Mat) throws -> Void] {
      var weights = try Mat(rows: 3, cols: 2, elements: [Float(1), 0, 0, 1, 1, 1])
      try set(weights)
      try weights.withUnsafeMutableBytes { bytes, _ in _ = unsafe bytes.initializeMemory(as: UInt8.self, repeating: 0) }
      try network.setInput(input)
      #expect(try network.forward().elements() == [14, 25] as [Float])
    }
  }

  /// Objects that keep the matrices of a struct. Later writes in Swift must not reach them.
  @Test func objectsKeepTheirOwnCopyOfAStruct() throws {
    func erase(_ matrix: inout Mat) throws {
      try matrix.withUnsafeMutableBytes { bytes, _ in _ = unsafe bytes.initializeMemory(as: UInt8.self, repeating: 0) }
    }
    let original = try CV.aruco.getPredefinedDictionary(.dict4x4_50)
    let expected = try original.bytesList.elements(as: UInt8.self)
    let detector = try CV.aruco.ArucoDetector()
    let size = Size(width: 3, height: 4)
    let corners = try Mat(rows: 4, cols: 1, channels: 3, elements: [Float(0), 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0])
    let ids = try Mat(rows: 1, cols: 1, elements: [Int32(0)])
    let makers: [(CV.aruco.Dictionary) throws -> CV.aruco.Dictionary] = [
      { try CV.aruco.ArucoDetector(dictionary: $0).getDictionary() },
      { try CV.aruco.ArucoDetector(dictionaries: [$0]).getDictionaries()[0] },
      { try CV.aruco.Board(objPoints: [corners], dictionary: $0, ids: ids).getDictionary() },
      { try CV.aruco.GridBoard(size: size, markerLength: 1, markerSeparation: 0.5, dictionary: $0).getDictionary() },
      { try CV.aruco.CharucoBoard(size: size, squareLength: 1, markerLength: 0.5, dictionary: $0).getDictionary() },
    ]
    for make in makers { #expect(try make(original).bytesList.elements() == expected) }

    var dictionary = original
    dictionary.bytesList = try original.bytesList.copy()
    try detector.setDictionary(dictionary)
    try erase(&dictionary.bytesList)
    #expect(try detector.getDictionary().bytesList.elements() == expected)
    dictionary.bytesList = try original.bytesList.copy()
    try detector.setDictionaries([dictionary])
    try erase(&dictionary.bytesList)
    #expect(try detector.getDictionaries()[0].bytesList.elements() == expected)

    let board = try CV.aruco.CharucoBoard(size: size, squareLength: 1, markerLength: 0.5, dictionary: original)
    let charuco = try CV.aruco.CharucoDetector(board: board)
    var parameters = try CV.aruco.CharucoParameters()
    parameters.cameraMatrix = try Mat(rows: 1, cols: 3, elements: [1.0, 2, 3])
    try charuco.setCharucoParameters(parameters)
    try erase(&parameters.cameraMatrix)
    #expect(try charuco.getCharucoParameters().cameraMatrix.elements() == [1.0, 2, 3])

    let checker = try CV.mcc.CChecker.create()
    for (set, get) in [(checker.setChartsRGB, { try checker.getChartsRGB(getStats: true) }),
                       (checker.setChartsYCbCr, { try checker.getChartsYCbCr() })]
      as [((Mat) throws -> Void, () throws -> Mat)] {
      var charts = try Mat(rows: 1, cols: 3, elements: [1.0, 2, 3])
      try set(charts)
      try erase(&charts)
      #expect(try get().elements() == [1.0, 2, 3])
    }
  }

  /// OpenCV creates these results and then returns without filling them.
  @Test func partlyWrittenResultsAreZero() throws {
    for _ in 0..<8 {
      do { _ = try Mat(rows: 3, cols: 1, elements: [Double](repeating: 5, count: 3)) }
      let singular = try Mat(rows: 3, cols: 3, elements: [1.0, 2, 3, 2, 4, 6, 1, 1, 1])
      let solution = try CV.solve(singular, Mat(rows: 3, cols: 1, elements: [1.0, 2, 3]))
      #expect(!solution.result)
      #expect(try doubles(solution.dst) == [0, 0, 0])
      let cubic = try CV.solveCubic(Mat(rows: 4, cols: 1, elements: [0.0, 0, 0, 0]))
      #expect(cubic.result == -1)
      #expect(try doubles(cubic.roots) == [0, 0, 0])
      var reused = try Mat(rows: 3, cols: 1, elements: [5.0, 5, 5])
      _ = try CV.solveCubic(Mat(rows: 4, cols: 1, elements: [0.0, 0, 0, 0]), into: &reused)
      #expect(try doubles(reused) == [0, 0, 0])
    }
  }

  @Test func structsStartWithTheValuesOfTheirConstructors() throws {
    let camera = CV.detail.CameraParams(R: Mat(), t: Mat())
    let matches = CV.detail.MatchesInfo(matches: [], inliersMask: [], H: Mat())
    let moments = Moments()
    try expectNumbers([camera.focal, camera.aspect, camera.ppx, camera.ppy, Double(matches.srcImgIdx),
                       Double(matches.dstImgIdx), Double(matches.numInliers), matches.confidence, moments.m00,
                       moments.nu03], "structDefaults")
  }
}
