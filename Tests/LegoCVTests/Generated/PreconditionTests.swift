import CLegoCVTesting
import Foundation
import Testing
@testable import LegoCV

/// Calls that would end the process, because OpenCV reads an index, a list or an empty object
/// without checking it.
@Suite(.checksKeptArguments) struct PreconditionTests {
  func rejected(_ call: () throws -> Void, _ location: SourceLocation = #_sourceLocation) {
    #expect(throws: OpenCVError.self, sourceLocation: location, performing: call)
  }

  func ones(_ rows: Int, _ cols: Int) throws -> Mat {
    try Mat(rows: rows, cols: cols, elements: Array(repeating: 1 as UInt8, count: rows * cols))
  }

  @Test func matrices() throws {
    rejected { _ = try CV.reduce(Mat(), params: ReduceParams()) }
    // A dimension of size zero is valid and gives the sum of nothing.
    let sums = try CV.reduce(Mat(shape: [0, 3], depth: .float32), params: ReduceParams(axes: [0]))
    #expect(try sums.elements() == [0, 0, 0] as [Float])

    let signature = try Mat(rows: 2, cols: 2, elements: [Float(1), 0, 1, 1])
    rejected { _ = try CV.EMD(signature, signature, distType: .user) }
    let cost = try Mat(rows: 2, cols: 2, elements: [Float(0), 1, 1, 0])
    #expect(try CV.EMD(signature, signature, distType: .user, cost: cost).result == 0)

    let board = try CV.aruco.CharucoBoard(size: Size(width: 4, height: 4), squareLength: 1, markerLength: 0.5,
                                          dictionary: CV.aruco.getPredefinedDictionary(.dict4x4_50))
    for ids in [[0, 1, 9], [-1, 1, 2], [0, 1, .max]] as [[Int32]] {
      rejected { _ = try board.checkCharucoCornersCollinear(Mat(rows: 1, cols: 3, elements: ids)) }
    }
    rejected { _ = try board.checkCharucoCornersCollinear(Mat(rows: 1, cols: 3)) }
    for (ids, collinear) in [([0, 1, 2], true), ([0, 1, 8], false)] as [([Int32], Bool)] {
      #expect(try board.checkCharucoCornersCollinear(Mat(rows: 1, cols: 3, elements: ids)) == collinear)
    }
  }

  @Test func masksAndBounds() throws {
    let (a, b) = (try Mat(rows: 2, cols: 3, elements: [1, 2, 3, 4, 5, 6] as [UInt8]), try ones(2, 3))
    let (fitting, large) = (try ones(2, 3), try ones(3, 3))
    #expect(try CV.add(a, b, mask: fitting).elements() == [2, 3, 4, 5, 6, 7] as [UInt8])
    #expect(try CV.add(a, Scalar(1), mask: fitting).elements() == [2, 3, 4, 5, 6, 7] as [UInt8])
    #expect(try CV.subtract(Scalar(7), a, mask: fitting).elements() == [6, 5, 4, 3, 2, 1] as [UInt8])
    // Operands and masks are broadcast.
    #expect(try CV.add(a, ones(1, 3), mask: fitting).elements() == [2, 3, 4, 5, 6, 7] as [UInt8])
    #expect(try CV.add(a, b, mask: Mat(rows: 1, cols: 3, elements: [1, 0, 1] as [UInt8])).elements() == [2, 0, 4, 5, 0, 7] as [UInt8])
    rejected { _ = try CV.add(a, b, mask: large) }
    rejected { _ = try CV.add(a, Scalar(1), mask: large) }
    rejected { _ = try CV.subtract(a, b, mask: large) }
    rejected { _ = try CV.subtract(Scalar(1), a, mask: large) }
    rejected { _ = try CV.bitwise_and(a, b, mask: large) }
    rejected { _ = try CV.bitwise_or(a, b, mask: large) }
    rejected { _ = try CV.bitwise_xor(a, Scalar(1), mask: large) }
    rejected { _ = try CV.minMaxLoc(Mat(), mask: fitting) }
    rejected { _ = try CV.normalize(Mat(), mask: fitting) }
    rejected { _ = try CV.copyTo(Mat(shape: [2, 0, 3]), mask: fitting) }
    rejected { _ = try CV.batchDistance(a, b, dtype: .float32, K: 1, mask: ones(2, 1)) }
    let nearest = try CV.batchDistance(a, b, dtype: .float32, K: 1, mask: Mat(rows: 2, cols: 2, elements: [0, 1, 1, 0] as [UInt8]))
    #expect(try nearest.nidx.elements() == [1, 0] as [Int32])
    let missing = try Mat(rows: 1, cols: 2, elements: [Float.nan, 1])
    rejected { _ = try CV.batchDistance(missing, missing, dtype: .float32, K: 1, crosscheck: true) }

    var gray = Mat()
    rejected { _ = try CV.thresholdWithMask(a, dst: &gray, mask: ones(1, 3), thresh: 2, maxval: 9, type: .binary) }
    rejected { _ = try CV.threshold(a, thresh: 2, maxval: 9, type: .mask) }

    let pixel = try Mat(rows: 1, cols: 1, channels: 3, elements: [1, 2, 3] as [UInt8])
    let bounds = try (Mat(rows: 3, cols: 1, elements: [0, 0, 0] as [Int32]), Mat(rows: 3, cols: 1, elements: [5, 5, 5] as [Int32]))
    #expect(try CV.inRange(pixel, lowerb: bounds.0, upperb: bounds.1).elements() == [255] as [UInt8])
    rejected { _ = try CV.inRange(pixel, lowerb: Mat(rows: 1, cols: 1, elements: [Int32(0)]), upperb: bounds.1) }
    rejected { _ = try CV.inRange(pixel, lowerb: bounds.0, upperb: Mat(rows: 1, cols: 1, elements: [Int32(5)])) }
    rejected { _ = try CV.inRange(Mat(rows: 1, cols: 1, channels: 5), lowerb: Scalar(0), upperb: Scalar(5)) }

    // Scalar(100) leaves nothing to draw for the second and third channel. Intel processors can't divide by that.
    var numbers = try Mat(rows: 2, cols: 2, depth: .int64, channels: 3)
    rejected { try CV.randu(&numbers, low: Scalar(0), high: Scalar(100)) }
    try CV.setRNGSeed(12345)
    try CV.randu(&numbers, low: Scalar(0), high: Scalar(100, 100, 100))
    try expect(numbers, matches: "Generated/randu")
    try CV.randu(&numbers, low: Scalar(0), high: Scalar(64))
    try expect(numbers, matches: "Generated/randuPowerOfTwo")
    rejected { try CV.randu(&numbers, low: ones(9, 1), high: ones(9, 1)) }
  }

  @Test func matrixShapes() throws {
    let square = try Mat(rows: 2, cols: 2, elements: [Float(2), 0, 0, 4])
    let volume = try Mat(shape: [1, 2, 2], depth: .float32)
    let nothing = try Mat(rows: 2, cols: 0, depth: .float32)
    rejected { _ = try CV.borderInterpolate(1, len: 0, borderType: .reflect101) }
    #expect(try CV.borderInterpolate(-1, len: 3, borderType: .reflect101) == 1)
    rejected { _ = try CV.gemm(square, square, alpha: 1, src3: nothing, beta: 1) }
    #expect(try CV.gemm(square, square, alpha: 1, src3: Mat(), beta: 1).elements() == [4, 0, 0, 16] as [Float])
    rejected { _ = try CV.transform(square, m: Mat(rows: 129, cols: 2, depth: .float32)) }
    rejected { _ = try CV.perspectiveTransform(Mat(rows: 1, cols: 1, depth: .float32, channels: 2), m: Mat(rows: 0, cols: 3, depth: .float32)) }
    rejected { _ = try CV.solve(square, nothing, flags: .svd) }
    rejected { _ = try CV.solve(Mat(rows: 3, cols: 2, depth: .float32), Mat(rows: 3, cols: 1, depth: .float32), flags: .eig) }
    #expect(try CV.solve(square, Mat(rows: 2, cols: 1, elements: [Float(2), 4]), flags: .eig).dst.shape == [2, 1])
    rejected { _ = try CV.SVDecomp(Mat(rows: 3, cols: 0, depth: .float32), flags: .fullUv) }
    rejected { _ = try CV.dct(volume) }
    rejected { _ = try CV.idct(volume) }
    rejected { _ = try CV.invert(volume, flags: .eig) }
    rejected { _ = try CV.eigen(volume) }
    rejected { _ = try CV.eigenNonSymmetric(volume) }
  }

  @Test func images() throws {
    let gray = try ones(4, 6)
    for (srn, rho) in [(-1, 1), (1, 20)] as [(Double, Double)] {
      rejected { _ = try CV.HoughLines(gray, rho: rho, theta: 0.1, threshold: 1, srn: srn, stn: 1) }
    }
    rejected { _ = try CV.HoughLinesP(gray, rho: 50, theta: 0.1, threshold: 1) }
    let outside = Point(x: 3, y: 0)
    rejected { _ = try CV.blur(gray, ksize: size(3, 3), anchor: outside) }
    rejected { _ = try CV.boxFilter(gray, ddepth: .uint8, ksize: size(3, 3), anchor: outside) }
    rejected { _ = try CV.sqrBoxFilter(gray, ddepth: .float32, ksize: size(3, 3), anchor: outside) }
    rejected { _ = try CV.spatialGradient(ones(4, 1)) }
    rejected { _ = try CV.Laplacian(Mat(rows: 4, cols: 4, depth: .float16), ddepth: .float16) }
    rejected { _ = try CV.pyrUp(Mat()) }
    rejected { _ = try CV.calcHist([gray], channels: [0], mask: Mat(), histSize: [0], ranges: [0, 256]) }
    rejected { _ = try CV.calcBackProject([gray], channels: [0], hist: ones(4, 1), ranges: [0, 256], scale: 1) }
    rejected { _ = try CV.EMD(Mat(rows: 1, cols: 0, depth: .float32), Mat(rows: 1, cols: 0, depth: .float32), distType: .l2) }
    var markers = try Mat(rows: 0, cols: 5, depth: .int32)
    rejected { try CV.watershed(Mat(rows: 0, cols: 5, channels: 3), markers: &markers) }

    let equalization = try CV.createCLAHE(tileGridSize: size(0, 8))
    rejected { _ = try equalization.apply(gray) }
    try equalization.setTilesGridSize(size(2, 2))
    try equalization.setBitShift(9)
    rejected { _ = try equalization.apply(gray) }
    try equalization.setBitShift(0)
    #expect(try equalization.apply(gray).shape == [4, 6])

    var volume = try Mat(shape: [2, 3, 4])
    rejected { try CV.ellipse(&volume, center: Point(x: 1, y: 1), axes: size(2, 2), angle: 0, startAngle: 0, endAngle: 360, color: Scalar(1)) }
    var drawing = try Mat(rows: 4, cols: 6)
    let contour = [Point(x: 1, y: 1), Point(x: 3, y: 1)]
    for hierarchy in [[Vec4i(-1, -1, 7, -1)], [Vec4i(-1, -1, -2, -1)]] {
      rejected { try CV.drawContours(&drawing, contours: [contour], contourIdx: -1, color: Scalar(1), hierarchy: hierarchy) }
    }
    rejected { try CV.drawContours(&drawing, contours: [contour, contour], contourIdx: -1, color: Scalar(1), hierarchy: [Vec4i(-1, -1, -1, -1)]) }
    try CV.drawContours(&drawing, contours: [contour], contourIdx: -1, color: Scalar(1), hierarchy: [Vec4i(-1, -1, -1, -1)])
    #expect(try drawing.elements().reduce(0) { $0 + Int($1 as UInt8) } == 3)

    // OpenCV writes three channels into an image with four.
    rejected { _ = try CV.demosaicing(ones(8, 8), code: .bayerBg2bgrVng, dstCn: 4) }
    rejected { _ = try CV.cvtColor(ones(8, 8), code: .bayerGr2bgrVng, dstCn: 4) }
    #expect(try CV.demosaicing(ones(8, 8), code: .bayerBg2bgrVng).channels == 3)
  }

  @Test func maps() throws {
    let image = try ones(3, 3)
    let (x, both) = (try Mat(rows: 3, cols: 3, depth: .float32), try Mat(rows: 3, cols: 3, depth: .float32, channels: 2))
    let (fixed, fractions) = (try Mat(rows: 3, cols: 3, depth: .int16, channels: 2), try Mat(rows: 3, cols: 3, depth: .int16))
    let identity = try Mat(rows: 2, cols: 3, elements: [Float(1), 0, 0, 0, 1, 0])
    rejected { _ = try CV.warpAffine(image, M: identity, dsize: size(3, 3), borderMode: .isolated) }
    rejected { _ = try CV.warpPerspective(image, M: Mat(rows: 3, cols: 3, elements: [Float(1), 0, 0, 0, 1, 0, 0, 0, 1]), dsize: size(3, 3), borderMode: .isolated) }
    rejected { _ = try CV.remap(image, map1: both, map2: Mat(), interpolation: .linear, borderMode: .isolated) }
    rejected { _ = try CV.remap(image, map1: x, map2: Mat(), interpolation: .linear) }
    rejected { _ = try CV.remap(image, map1: fixed, map2: Mat(), interpolation: .linear) }
    #expect(try CV.remap(image, map1: fixed, map2: Mat(), interpolation: .nearest).elements() == Array(repeating: UInt8(1), count: 9))
    #expect(try CV.remap(image, map1: both, map2: Mat(), interpolation: .linear).elements() == Array(repeating: UInt8(1), count: 9))

    let (int16, float32) = (MatType(.int16, channels: 2), MatType(.float32))
    rejected { _ = try CV.convertMaps(x, Mat(), dstmap1type: int16) }
    rejected { _ = try CV.convertMaps(fixed, fractions, dstmap1type: float32, nninterpolation: true) }
    // OpenCV would leave the second map unwritten.
    rejected { _ = try CV.convertMaps(fixed, fractions, dstmap1type: int16) }
    #expect(try CV.convertMaps(fixed, fractions, dstmap1type: float32).dstmap2.depth == .float32)
    #expect(try CV.convertMaps(x, x, dstmap1type: int16).dstmap2.depth == .uint16)
  }

  @Test func fileStorages() throws {
    for name in ["a.yml", "a.xml", "a.json"] {
      let storage = try FileStorage(filename: name, flags: [.write, .memory])
      rejected { try storage.endWriteStruct() }
      try storage.startWriteStruct("outer", flags: .map)
      try storage.startWriteStruct("inner", flags: .seq)
      try storage.write("", val: 7)
      try storage.endWriteStruct()
      try storage.endWriteStruct()
      // OpenCV could neither continue nor be destroyed after this.
      rejected { try storage.endWriteStruct() }
      rejected { try storage.startWriteStruct("", flags: .map) }
      rejected { try storage.endWriteStruct() }
      try storage.startWriteStruct("open", flags: .map)
      let text = try storage.releaseAndGetString()
      #expect(text.contains("inner") && text.contains("7") && text.contains("open"))
      rejected { try storage.endWriteStruct() }
      rejected { try storage.write("a", val: 1) }
      rejected { try storage.write("a", val: ["text"]) }
      rejected { try storage.startWriteStruct("a", flags: .map) }
      rejected { try storage.writeComment("a") }
      #expect(try storage.open(name, flags: [.write, .memory]))
      rejected { try storage.endWriteStruct() }
    }
  }

  @Test func features() throws {
    let image = try ones(64, 64)
    let (fitting, small) = (try ones(64, 64), try ones(5, 64))
    for detector in try [FastFeatureDetector.create(), SimpleBlobDetector.create(), ORB.create()] as [Feature2D] {
      rejected { _ = try detector.detect(image, mask: small) }
      rejected { _ = try detector.detect([image, image], masks: [fitting, small]) }
      rejected { _ = try detector.detect([image], masks: [fitting, fitting]) }
      #expect(try detector.detect(image, mask: fitting).isEmpty)
      #expect(try detector.detect([image, image], masks: [fitting, Mat()]).count == 2)
    }
    rejected { _ = try AffineFeature.create(SIFT.create(), maxTilt: 1).detectAndCompute(image, mask: small) }

    let points = try [KeyPoint(x: 9, y: 9, size: 3), KeyPoint(x: 20, y: 20, size: 3)]
    func draw(_ matches: [[DMatch]], mask: [[UInt8]] = []) throws -> Mat {
      var drawing = Mat()
      try CV.drawMatches(image, keypoints1: points, img2: image, keypoints2: points, matches1to2: matches,
                         outImg: &drawing, matchColor: Scalar(9), singlePointColor: Scalar(1), matchesMask: mask)
      return drawing
    }
    let match = try DMatch(queryIdx: 1, trainIdx: 0, distance: 0)
    for (query, train) in [(2, 0), (-1, 0), (0, 2), (0, -1)] {
      let outside = try DMatch(queryIdx: query, trainIdx: train, distance: 0)
      rejected { _ = try draw([[match, outside]]) }
      #expect(try draw([[match, outside]], mask: [[1, 0]]).shape == [64, 128])
    }
    rejected { _ = try draw([[match, match]], mask: [[1]]) }
    #expect(try draw([[match, match]], mask: [[1, 0]]).elements() == draw([[match]]).elements() as [UInt8])
  }

  @Test func approximateSearch() throws {
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: file) }
    let items = try Mat(rows: 3, cols: 2, elements: [Float(9), 9, 1, 3, -4, 0])
    let query = try Mat(rows: 1, cols: 2, elements: [Float(1), 2])
    let index = try ANNIndex.create(2)
    // After a failure or with items OpenCV returns false or true and ends the process later.
    rejected { _ = try index.setOnDiskBuild(file.path + "/missing") }
    #expect(try index.setOnDiskBuild(file.path))
    rejected { try index.load(file.path + ".missing") }
    try index.addItems(items)
    rejected { _ = try index.setOnDiskBuild(file.path) }
    try index.build(trees: 2)
    #expect(try index.knnSearch(query, knn: 1).indices.elements() == [1] as [Int32])
    for count in [1, 3] {
      rejected { _ = try index.knnSearch(Mat(rows: 1, cols: count, depth: .float32), knn: 1) }
    }
  }

  @Test func markers() throws {
    let dictionary = try CV.aruco.getPredefinedDictionary(.dict4x4_50)
    let image = try ones(64, 64)
    let (bytes, numbers) = (try ones(1, 1), try Mat(rows: 1, cols: 1, elements: [Int32(0)]))
    let quad = try Mat(rows: 1, cols: 4, channels: 2, elements: [Float(5), 5, 30, 5, 30, 30, 5, 30])
    let board = try CV.aruco.GridBoard(size: size(2, 2), markerLength: 1, markerSeparation: 0.3, dictionary: dictionary)
    rejected { _ = try CV.aruco.GridBoard(size: size(-2, -2), markerLength: 1, markerSeparation: 0.3, dictionary: dictionary) }
    rejected { _ = try board.matchImagePoints([quad], detectedIds: bytes) }
    rejected { _ = try board.matchImagePoints([quad, Mat()], detectedIds: Mat(rows: 1, cols: 2, elements: [Int32(0), 1])) }
    #expect(try board.matchImagePoints([quad], detectedIds: numbers).objPoints.shape[0] == 4)

    let detector = try CV.aruco.ArucoDetector(dictionary: dictionary)
    func refine(_ corners: Mat, _ ids: Mat, _ rejectedCorner: Mat) throws {
      var (corners, ids, others) = ([corners], ids, [rejectedCorner])
      _ = try detector.refineDetectedMarkers(image, board: board, detectedCorners: &corners, detectedIds: &ids, rejectedCorners: &others)
    }
    rejected { try refine(quad, bytes, quad) }
    rejected { try refine(Mat(), numbers, quad) }
    rejected { try refine(quad, numbers, Mat()) }
    try refine(quad, numbers, quad)

    let chessboard = try CV.aruco.CharucoBoard(size: size(3, 3), squareLength: 1, markerLength: 0.5, dictionary: dictionary)
    let boardDetector = try CV.aruco.CharucoDetector(board: chessboard)
    for (corner, ids) in [(quad, bytes), (try Mat(rows: 1, cols: 1, depth: .float32, channels: 2), numbers)] {
      var (corners, ids) = ([corner], ids)
      rejected { _ = try boardDetector.detectBoard(image, markerCorners: &corners, markerIds: &ids) }
      rejected { _ = try boardDetector.detectDiamonds(image, markerCorners: &corners, markerIds: &ids) }
    }

    var drawing = try Mat(rows: 64, cols: 64, channels: 3)
    rejected { try CV.aruco.drawDetectedMarkers(&drawing, corners: [quad], ids: bytes) }
    rejected { try CV.aruco.drawDetectedDiamonds(&drawing, diamondCorners: [quad], diamondIds: numbers) }
    let corner = try Mat(rows: 1, cols: 1, channels: 2, elements: [Float(9), 9])
    rejected { try CV.aruco.drawDetectedCornersCharuco(&drawing, charucoCorners: corner, charucoIds: bytes) }
    #expect(try drawing.elements().allSatisfy { $0 as UInt8 == 0 })
    try CV.aruco.drawDetectedMarkers(&drawing, corners: [quad], ids: numbers)
    try CV.aruco.drawDetectedDiamonds(&drawing, diamondCorners: [quad], diamondIds: Mat(rows: 1, cols: 1, channels: 4, elements: [Int32(0), 1, 2, 3]))
    try CV.aruco.drawDetectedCornersCharuco(&drawing, charucoCorners: corner, charucoIds: numbers)
    #expect(try drawing.elements().contains { $0 as UInt8 != 0 })

    // One byte per rotation holds 8 of 100 bits.
    let short = try CV.aruco.Dictionary(bytesList: Mat(rows: 2, cols: 1, channels: 4), markerSize: 10)
    rejected { _ = try short.identify(ones(10, 10), maxCorrectionRate: 1) }
    rejected { _ = try short.getDistanceToId(ones(10, 10), id: 0) }
    rejected { _ = try CV.aruco.ArucoDetector(dictionary: short) }
    rejected { _ = try CV.aruco.ArucoDetector(dictionaries: [dictionary, short]) }
    rejected { try detector.setDictionary(short) }
    rejected { _ = try CV.aruco.CharucoBoard(size: size(3, 3), squareLength: 1, markerLength: 0.5, dictionary: short) }
    for shape in [size(0, 0), size(1, 1), size(-2, 3)] {
      rejected { _ = try CV.findCirclesGrid(image, patternSize: shape, flags: .asymmetricGrid) }
    }
  }

  @Test func subdivisions() throws {
    let empty = try Subdiv2D()
    let filled = try Subdiv2D(rect: Rect(x: 0, y: 0, width: 10, height: 10))
    _ = try filled.insert(Point2f(x: 2, y: 3))
    for (subdivision, numbers) in [(empty, [0, 4, -1]), (filled, [-1, 1 << 20, .min, .max].map { Int(Int32(clamping: $0)) })] {
      for number in numbers {
        rejected { _ = try subdivision.nextEdge(number) }
        rejected { _ = try subdivision.getEdge(number, nextEdgeType: .nextAroundOrg) }
        rejected { _ = try subdivision.edgeOrg(number) }
        rejected { _ = try subdivision.edgeDst(number) }
        rejected { _ = try subdivision.getVertex(number) }
        rejected { _ = try subdivision.getVoronoiFacetList([number]) }
      }
    }
    rejected { _ = try empty.insert(Point2f(x: 2, y: 3)) }
    rejected { _ = try empty.locate(Point2f(x: 2, y: 3)) }
    rejected { _ = try empty.findNearest(Point2f(x: 2, y: 3)) }
    #expect(try empty.getEdgeList().isEmpty && empty.getTriangleList().isEmpty && empty.getLeadingEdgeList().isEmpty)
    #expect(try empty.getVoronoiFacetList([]).facetList.isEmpty)
    #expect(try filled.getVertex(4).result == Point2f(x: 2, y: 3))
    #expect(try filled.getVoronoiFacetList([4]).facetCenters == [Point2f(x: 2, y: 3)])
  }

  @Test func searchIndexes() throws {
    let index = try CV.flann.Index()
    let query = try Mat(rows: 1, cols: 2, elements: [Float(1), 2])
    rejected { _ = try index.knnSearch(query, knn: 1) }
    rejected { _ = try index.radiusSearch(query, radius: 1, maxResults: 1) }
    rejected { try index.save("/dev/null") }
    #expect(try !index.load(query, filename: "missing"))
    rejected { _ = try index.knnSearch(query, knn: 1) }

    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: file) }
    let features = try Mat(rows: 3, cols: 2, elements: [Float(9), 9, 1, 3, -4, 0])
    try features.withHandle { handle throws(OpenCVError) in
      try unsafe check(lcvt_save_search_index(handle, file.path))
    }
    #expect(try index.load(features, filename: file.path))
    let nearest = try index.knnSearch(query, knn: 2)
    #expect(try nearest.indices.elements() == [1, 2] as [Int32])
    #expect(try nearest.dists.elements() == [1, 29] as [Float])
    let close = try index.radiusSearch(query, radius: 2, maxResults: 3)
    #expect(try close.result == 1 && close.indices.elements() == [1] as [Int32])
    // OpenCV would read past the end of a shorter query.
    rejected { _ = try index.knnSearch(Mat(rows: 1, cols: 1, elements: [Float(1)]), knn: 1) }
    rejected { _ = try index.radiusSearch(Mat(rows: 1, cols: 1, elements: [Float(1)]), radius: 1, maxResults: 1) }
    try index.release()
    rejected { _ = try index.knnSearch(query, knn: 1) }
  }

  @Test func networks() throws {
    let empty = try CV.dnn.Net()
    rejected { _ = try empty.getLayerShapes([], netInputTypes: [], layerId: 0) }
    rejected { _ = try empty.getFLOPS([], netInputTypes: []) }
    rejected { _ = try empty.getMemoryConsumption([], netInputTypes: []) }
    rejected { _ = try empty.getParam(0, numParam: -1) }
    rejected { _ = try empty.registerOutput("out", layerId: 0, outputPort: -9_999_999) }

    let network = try CV.dnn.readNetFromONNX(fixture("Generated/network").elements())
    for index in [-1, 2] {
      rejected { _ = try network.getParam(0, numParam: index) }
      rejected { _ = try network.getParam("gemm", numParam: index) }
      rejected { try network.setParam(0, numParam: index, blob: Mat(rows: 1, cols: 2, depth: .float32)) }
      rejected { try network.setParam("gemm", numParam: index, blob: Mat(rows: 1, cols: 2, depth: .float32)) }
    }
    // The next forward would read bytes as floats.
    rejected { try network.setParam(0, numParam: 0, blob: Mat(rows: 3, cols: 2)) }
    rejected { try network.setParam("gemm", numParam: 0, blob: Mat(rows: 3, cols: 2)) }
    rejected { _ = try network.getLayer(0).finalize([], outputs: []) }
    try network.setInput(Mat(rows: 1, cols: 3, elements: [Float(1), 2, 3]))
    try expect(network.forward(), matches: "Generated/networkOutput")
  }

  @Test func vocabularyCanBeSetAfterBeamSearchOptions() throws {
    // A one-node ONNX graph reshapes three pixels into one time step of CTC scores
    // (blank, a, b). All protobuf field lengths in this graph fit in one byte.
    func field(_ number: UInt8, _ bytes: [UInt8]) -> [UInt8] {
      [number * 8 + 2, UInt8(bytes.count)] + bytes
    }
    func tensor(_ name: String, _ shape: [UInt8]) -> [UInt8] {
      let dimensions = shape.flatMap { field(1, [8, $0]) }
      let type = [UInt8(8), 1] + field(2, dimensions)
      return field(1, Array(name.utf8)) + field(2, field(1, type))
    }
    let node = field(1, [120]) + field(1, [115]) + field(2, [121]) + field(4, Array("Reshape".utf8))
    let shape = [UInt8(8), 3, 16, 7, 56, 1, 56, 1, 56, 3] + field(8, [115])
    let graph = field(1, node) + field(2, [103]) + field(5, shape)
      + field(11, tensor("x", [1, 1, 1, 3])) + field(12, tensor("y", [1, 1, 3]))
    let network = try CV.dnn.readNetFromONNX([UInt8(8), 8] + field(7, graph) + field(8, [8, 13]))
    let frame = try Mat(rows: 1, cols: 3, elements: [UInt8(0), 10, 1])
    let recognition = try CV.dnn.TextRecognitionModel(network: network)
    try recognition.setInputParams(size: Size(width: 3, height: 1))
    _ = try recognition.setDecodeType("CTC-prefix-beam-search")
    _ = try recognition.setDecodeOptsCTCPrefixBeamSearch(10, vocPruneSize: 5)
    _ = try recognition.setVocabulary(["a", "b"])
    rejected { _ = try recognition.recognize(frame) }
    _ = try recognition.setDecodeOptsCTCPrefixBeamSearch(10, vocPruneSize: 4)
    rejected { _ = try recognition.recognize(frame, roiRects: []) }
    _ = try recognition.setDecodeType("CTC-greedy")
    #expect(try recognition.recognize(frame) == "a")
    _ = try recognition.setDecodeType("CTC-prefix-beam-search")
    _ = try recognition.setDecodeOptsCTCPrefixBeamSearch(10, vocPruneSize: 3)
    #expect(try recognition.recognize(frame) == "a")
    #expect(try recognition.recognize(frame, roiRects: []) == ["a"])
    _ = try recognition.setVocabulary(["a"])
    rejected { _ = try recognition.recognize(frame) }
  }
}
