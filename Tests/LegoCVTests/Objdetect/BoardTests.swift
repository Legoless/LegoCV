import LegoCV
import Testing

func expectQuads(_ corners: [Mat], _ name: String, tolerance: Double = 0,
                 sourceLocation: SourceLocation = #_sourceLocation) throws {
  var values = [Double(corners.count)]
  for point in corners {
    try #require(point.depth == .float32 && point.channels == 2 && point.elementCount == 8,
                 sourceLocation: sourceLocation)
    values += try doubles(point)
  }
  try expectNumbers(values, "boards/" + name, tolerance: tolerance, sourceLocation: sourceLocation)
}

@Suite(.checksKeptArguments) struct BoardTests {
  private func dictionary() throws -> CV.aruco.Dictionary {
    try CV.aruco.getPredefinedDictionary(.dict5x5_50)
  }

  private func grid() throws -> CV.aruco.GridBoard {
    let ids = try Mat(shape: [6], elements: [Int32(9), 3, 17, 26, 2, 7])
    return try CV.aruco.GridBoard(size: Size(width: 3, height: 2), markerLength: 4, markerSeparation: 1,
                                  dictionary: dictionary(), ids: ids)
  }

  private func chessboard() throws -> CV.aruco.CharucoBoard {
    try CV.aruco.CharucoBoard(size: Size(width: 5, height: 4), squareLength: 2, markerLength: 1.25,
                              dictionary: dictionary())
  }

  private func pose(_ pair: (objPoints: Mat, imgPoints: Mat), _ name: String) throws {
    let camera = try Mat(rows: 3, cols: 3, elements: [387.0, 0, 123, 0, 394, 93, 0, 0, 1])
    try expect(pair.objPoints, matches: "boards/\(name)Object")
    // ChArUco refines corner coordinates on a Float patch.
    try expect(pair.imgPoints, matches: "boards/\(name)Image", Tolerance(maximum: 5e-5, share: 1))
    let estimate = try CV.solvePnP(pair.objPoints, imagePoints: pair.imgPoints, cameraMatrix: camera, distCoeffs: Mat())
    try #require(estimate.result)
    // The planar solve propagates the subpixel rounding through least squares.
    let fit = Tolerance(maximum: 2e-5, share: 1)
    try expect(estimate.rvec, matches: "boards/\(name)Rotation", fit)
    try expect(estimate.tvec, matches: "boards/\(name)Translation", fit)
  }

  @Test func gridLayoutAndTwoBoardInitializers() throws {
    let board = try grid()
    let size = try board.getGridSize(), bound = try board.getRightBottomCorner()
    var geometry = try [Double(size.width), Double(size.height), Double(board.getMarkerLength()),
                        Double(board.getMarkerSeparation()), Double(bound.x), Double(bound.y), Double(bound.z)]
    let ids = try board.getIds(), squares = try board.getObjPoints(), dict = try board.getDictionary()
    geometry += ids.map(Double.init)
    geometry += squares.joined().flatMap { [Double($0.x), Double($0.y), Double($0.z)] }
    try expectNumbers(geometry, "boards/grid")
    try expect(dict.bytesList, matches: "boards/dictionary")
    let canvas = Size(width: 248, height: 168)
    try expect(board.generateImage(canvas, marginSize: 12), matches: "boards/grid")
    let copy = try CV.aruco.Board(objPoints: squares, dictionary: dict, ids: ids)
    let mats = try squares.map { row in
      try Mat(shape: [row.count], channels: 3, elements: row.flatMap { [$0.x, $0.y, $0.z] })
    }
    let fromMats = try CV.aruco.Board(objPoints: mats, dictionary: dict,
                                      ids: Mat(shape: [ids.count], elements: ids.map(Int32.init)))
    for duplicate in [copy, fromMats] {
      var image = Mat()
      try duplicate.generateImage(canvas, marginSize: 12, into: &image)
      try expect(image, matches: "boards/copy")
      let found = try CV.aruco.ArucoDetector(dictionary: dict).detectMarkers(image)
      try expect(found.ids, matches: "boards/ids")
      try expectQuads(found.corners, "corners")
      try expectQuads(found.rejectedImgPoints, "rejected")
      try pose(duplicate.matchImagePoints(found.corners, detectedIds: found.ids), "grid")
      var marked = try CV.cvtColor(image, code: .gray2bgr)
      try CV.aruco.drawDetectedMarkers(&marked, corners: found.corners, ids: found.ids, borderColor: Scalar(21, 183, 41))
      try expect(marked, matches: "boards/marked")
    }
  }

  @Test func confidenceAndRecoveryOfAMissingMarker() throws {
    let board = try grid(), image = try fixture("boards/copy")
    let detector = try CV.aruco.ArucoDetector(dictionary: dictionary())
    let found = try detector.detectMarkersWithConfidence(image)
    try expect(found.ids, matches: "boards/confidentIds")
    try expect(found.markersConfidence, matches: "boards/confidence")
    try expectQuads(found.corners, "confidentCorners")
    try expectQuads(found.rejectedImgPoints, "confidentRejected")
    var corners = found.corners
    let ids = try found.ids.elements(as: Int32.self)
    var kept = try Mat(shape: [ids.count - 1], elements: Array(ids.dropLast()))
    let last = corners.popLast()
    var rejected = [try #require(last)]
    let recovered = try detector.refineDetectedMarkers(image, board: board, detectedCorners: &corners,
                                                       detectedIds: &kept, rejectedCorners: &rejected)
    try expect(recovered, matches: "boards/recovered")
    try expect(kept, matches: "boards/refinedIds")
    try expectQuads(corners, "refinedCorners")
    #expect(rejected.isEmpty)
    try expectQuads(found.corners, "confidentCorners")
  }

  @Test func chessboardPatternAndNearestMarkers() throws {
    let board = try chessboard(), size = try board.getChessboardSize()
    var geometry = try [Double(size.width), Double(size.height), Double(board.getSquareLength()),
                        Double(board.getMarkerLength()), board.getLegacyPattern() ? 1.0 : 0]
    try board.setLegacyPattern(true)
    geometry.append(try board.getLegacyPattern() ? 1 : 0)
    try expect(board.generateImage(Size(width: 276, height: 226), marginSize: 13), matches: "boards/legacy")
    try board.setLegacyPattern(false)
    geometry += try board.getChessboardCorners().flatMap { [Double($0.x), Double($0.y), Double($0.z)] }
    for groups in try [board.getNearestMarkerIdx(), board.getNearestMarkerCorners()] {
      for row in groups { geometry += [Double(row.count)] + row.map(Double.init) }
    }
    for values in [[Int32(0), 1, 3], [0, 2, 5]] {
      let ids = try Mat(shape: [3], elements: values)
      geometry.append(try board.checkCharucoCornersCollinear(ids) ? 1 : 0)
    }
    try expectNumbers(geometry, "boards/charuco")
    for outOfRange: Int32 in [-1, 12] {
      let ids = try Mat(shape: [3], elements: [0, 1, outOfRange])
      #expect(throws: OpenCVError.self) { try board.checkCharucoCornersCollinear(ids) }
    }
  }

  @Test func chessboardDetectionMatchingAndPose() throws {
    let board = try chessboard()
    let image = try board.generateImage(Size(width: 276, height: 226), marginSize: 13)
    try expect(image, matches: "boards/charuco")
    let detector = try CV.aruco.CharucoDetector(board: board)
    let fresh = try detector.detectBoard(image)
    // ChArUco uses iterative Float subpixel refinement on the detected grid.
    let subpixel = Tolerance(maximum: 5e-5, share: 1)
    try expect(fresh.charucoCorners, matches: "boards/chessCorners", subpixel)
    try expect(fresh.charucoIds, matches: "boards/chessIds")
    try pose(board.matchImagePoints(fresh.charucoCorners, detectedIds: fresh.charucoIds), "charuco")
    var markers = [Mat](), ids = Mat()
    let detected = try detector.detectBoard(image, markerCorners: &markers, markerIds: &ids)
    try expectQuads(markers, "markers")
    try expect(ids, matches: "boards/markerIds")
    try expect(detected.charucoCorners, matches: "boards/chessCorners", subpixel)
    try expect(detected.charucoIds, matches: "boards/chessIds")
    var corners = Mat(), matched = Mat()
    try detector.detectBoard(image, markerCorners: &markers, markerIds: &ids, into: &corners, charucoIds: &matched)
    try expect(corners, matches: "boards/chessCorners", subpixel)
    try expect(matched, matches: "boards/chessIds")
    var marked = try CV.cvtColor(image, code: .gray2bgr)
    try CV.aruco.drawDetectedCornersCharuco(&marked, charucoCorners: corners, charucoIds: matched,
                                           cornerColor: Scalar(78, 42, 213))
    try expect(marked, matches: "boards/chessMarks")
    let wrong = try Mat(shape: [12], depth: .float32)
    #expect(throws: OpenCVError.self) { try board.matchImagePoints(wrong, detectedIds: matched) }
    #expect(throws: OpenCVError.self) { try board.matchImagePoints(corners, detectedIds: Mat()) }
  }

  @Test func charucoCornerVectorsMatchAsRowsAndColumns() throws {
    let board = try chessboard(), corners = try fixture("boards/chessCorners"), ids = try fixture("boards/chessIds")
    let n = ids.elementCount
    for shape in [[1, n], [n, 1]] {
      let vector = try corners.reshaped(to: shape)
      let pair = try board.matchImagePoints(vector, detectedIds: ids)
      try expect(pair.objPoints, matches: "boards/charucoObject")
      try expect(pair.imgPoints, matches: "boards/charucoImage")
    }
    let grid = try corners.reshaped(to: [3, 4])
    #expect(throws: OpenCVError.self) { try board.matchImagePoints(grid, detectedIds: ids) }
    // A row of four ChArUco points is not a list of four ArUco markers.
    let four = try grid.region(rows: 0..<1, cols: 0..<4)
    let square = try self.grid()
    let markerIds = try Mat(shape: [4], elements: [Int32(9), 3, 17, 26])
    #expect(throws: OpenCVError.self) { try square.matchImagePoints(four, detectedIds: markerIds) }
  }

  @Test func diamondWithNewBoardAndSuppliedMarkers() throws {
    let layout = try Mat(shape: [4], elements: [Int32(8), 3, 42, 18])
    let diamond = try CV.aruco.CharucoBoard(size: Size(width: 3, height: 3), squareLength: 2, markerLength: 1.25,
                                            dictionary: dictionary(), ids: layout)
    let detector = try CV.aruco.CharucoDetector(board: chessboard())
    try detector.setBoard(diamond)
    let image = try detector.getBoard().generateImage(Size(width: 174, height: 174), marginSize: 12)
    try expect(image, matches: "boards/diamond")
    let fresh = try detector.detectDiamonds(image)
    // The four chessboard corners in the diamond use subpixel refinement too.
    try expectQuads(fresh.diamondCorners, "diamonds", tolerance: 5e-5)
    try expect(fresh.diamondIds, matches: "boards/diamondIds")
    var markers = [Mat](), ids = Mat()
    let found = try detector.detectDiamonds(image, markerCorners: &markers, markerIds: &ids)
    try expectQuads(markers, "diamondCorners")
    try expect(ids, matches: "boards/diamondMarkers")
    try expectQuads(found.diamondCorners, "diamonds", tolerance: 5e-5)
    try expect(found.diamondIds, matches: "boards/diamondIds")
    var diamondIds = Mat()
    let corners = try detector.detectDiamonds(image, markerCorners: &markers, markerIds: &ids, into: &diamondIds)
    try expectQuads(corners, "diamonds", tolerance: 5e-5)
    try expect(diamondIds, matches: "boards/diamondIds")
    var marked = try CV.cvtColor(image, code: .gray2bgr)
    try CV.aruco.drawDetectedDiamonds(&marked, diamondCorners: corners, diamondIds: diamondIds,
                                     borderColor: Scalar(210, 57, 14))
    try expect(marked, matches: "boards/diamondMarks")
  }
}
