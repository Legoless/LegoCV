import Testing
@testable import LegoCV

/// Small scalar, enum and struct results from the standalone ReferenceFixtures program.
func expectNumbers(
  _ values: [Double], _ name: String, tolerance: Double = 0,
  sourceLocation: SourceLocation = #_sourceLocation
) throws {
  let expected = try fixture("Generated/\(name)").elements(as: Double.self)
  try #require(values.count == expected.count, sourceLocation: sourceLocation)
  for (value, reference) in zip(values, expected) {
    #expect(abs(value - reference) <= tolerance, "\(name): \(value) vs \(reference)", sourceLocation: sourceLocation)
  }
}

func referenceString(_ name: String) throws -> String {
  String(decoding: try fixture("Generated/\(name)").elements(as: UInt8.self), as: UTF8.self)
}

@Suite(.checksKeptArguments) struct GeneratedCoreTests {
  @Test func arithmeticAndOutputParameters() throws {
    let a = try Mat(rows: 2, cols: 2, elements: [4.0, 1, 2, 3])
    let b = try Mat(rows: 2, cols: 2, elements: [1.0, 3, 0, 5])
    try expect(CV.gemm(a, b, alpha: 2, src3: a, beta: -1, flags: .gemm1T), matches: "Generated/gemm")
    try expect(CV.sort(a, flags: [.everyColumn, .descending]), matches: "Generated/sort")
    try expect(CV.dft(a, flags: .complexOutput), matches: "Generated/dft")
    let solution = try CV.solve(a, b, flags: .lu)
    try expect(solution.dst, matches: "Generated/solve")
    let svd = try CV.SVDecomp(a, flags: .fullUv)
    // Floating point implementations of the SVD can round the last few bits differently.
    try expect(svd.w, matches: "Generated/svd", Tolerance(maximum: 1e-12, share: 1))
    var mean = Mat()
    let covariance = try CV.calcCovarMatrix(a, mean: &mean, flags: [.normal, .rows, .scale])
    try expect(covariance, matches: "Generated/covariance")
    try expect(mean, matches: "Generated/average")
    let objective = try Mat(rows: 1, cols: 2, elements: [2.0, 3])
    let constraints = try Mat(rows: 3, cols: 3, elements: [1.0, 0, 4, 0, 1, 3, 1, 1, 5])
    let lp = try CV.solveLP(objective, Constr: constraints)
    try expect(lp.z, matches: "Generated/lp")
    let assignment = try CV.linearAssignment(a)
    let extrema = try CV.minMaxLoc(a)
    let stats = try CV.meanStdDev(a)
    let values = [
      solution.result ? 1.0 : 0, Double(lp.result.rawValue), assignment.result
    ] + assignment.assignment.map(Double.init)
    let locations = [extrema.minLoc.x, extrema.minLoc.y, extrema.maxLoc.x, extrema.maxLoc.y].map(Double.init)
    let numbers = try [CV.norm(a, b, normType: .l1), CV.sum(a).v0] + stats.mean + stats.stddev
    try expectNumbers(values + [extrema.minVal, extrema.maxVal] + locations + numbers + [Double(CV.cubeRoot(27))], "math")
    try expect(CV.compare(a, Scalar(2), cmpop: .ge), matches: "Generated/compare")
    try expect(CV.add(a, Scalar(1.5), dtype: .float32), matches: "Generated/add")
    try expect(CV.add(Scalar(1.5), a, dtype: .float32), matches: "Generated/add")
    try expect(CV.transpose(a, order: [1, 0]), matches: "Generated/transpose")
    let params = try ReduceParams(rtype: .sum, axes: [1], dtype: .float64)
    try expect(CV.reduce(a, params: params), matches: "Generated/reduce")
    try expect(CV.reduce(a, dim: 1, rtype: .sum, dtype: .float64), matches: "Generated/reduce")
    #expect(try CV.getVersionString() == referenceString("version"))
  }

  @Test func defaultAndRequestedNeighbours() throws {
    let x = try Mat(rows: 3, cols: 2, elements: [Float(0), 0, 3, 4, 6, 8])
    let all = try CV.batchDistance(x, x, dtype: .float32)
    try expect(all.dist, matches: "Generated/distances")
    #expect(all.nidx.isEmpty)
    let one = try CV.batchDistance(x, x, dtype: .float32, K: 1)
    try expect(one.nidx, matches: "Generated/indices")
    var (dist, indices) = one
    try CV.batchDistance(x, x, dtype: .float32, into: &dist, nidx: &indices)
    try expect(dist, matches: "Generated/distances")
    #expect(indices.isEmpty)
  }

  @Test func criteriaAndShapes() throws {
    let x = try Mat(rows: 3, cols: 2, elements: [Float(0), 0, 3, 4, 6, 8])
    var labels = Mat()
    let criteria = TermCriteria(type: .count, maxCount: 5, epsilon: 0)
    let k = try CV.kmeans(x, K: 1, bestLabels: &labels, criteria: criteria, attempts: 1, flags: .ppCenters)
    try expectNumbers([k.result] + doubles(k.centers), "cluster")
    let shape = MatShape([1, 3, 2, 4], layout: .nchw)
    let converted = try shape.toLayout(.nhwc)
    let flat = try shape.flatten(startAxis: 1, endAxis: 2)
    var expanded = try shape.squeeze(axes: [0]).unsqueeze([0])
    let sizes = try #require(converted.sizes)
    let flattened = try #require(flat.sizes)
    let restored = try #require(expanded.sizes)
    let values = [sizes[1], sizes[2], sizes[3], converted.layout.rawValue, flattened[1], restored[1]]
    try expanded.erase(1)
    let erased = try #require(expanded.sizes)
    let tail = try [shape.hasSymbols() ? 1 : 0, erased.count, erased[1]]
    try expectNumbers((values + tail).map(Double.init), "shape")
    #expect(throws: OpenCVError.self) { try expanded.erase(-1) }
    #expect(throws: OpenCVError.self) { try expanded.erase(erased.count) }
    try expanded.clear()
    #expect(try expanded.empty())
    #expect(try MatShape([]).isScalar())
    #expect(throws: OpenCVError.self) { try MatShape([Int](repeating: 1, count: 11)).empty() }
  }

  @Test func geometryAndInoutValues() throws {
    let box = try RotatedRect(center: Point2f(x: 5, y: 6), size: Size2f(width: 4, height: 2), angle: 30)
    let bounds = try box.boundingRect()
    let exact = try box.boundingRect2f()
    let points = try box.points()
    let area = try CV.rectangleIntersectionArea(
      Rect2d(x: 0, y: 0, width: 6, height: 3), b: Rect2d(x: 2, y: 1, width: 7, height: 5))
    var start = Point(x: -3, y: 5)
    var end = Point(x: 21, y: 5)
    let clipped = try CV.clipLine(Rect(width: 12, height: 12), pt1: &start, pt2: &end)
    let integer = [bounds.x, bounds.y, bounds.width, bounds.height].map(Double.init)
    let precise = [exact.x, exact.y, exact.width, exact.height, points[0].x, points[0].y].map(Double.init)
    let line = [clipped ? 1 : 0, start.x, start.y, end.x, end.y].map(Double.init)
    // Corners use single-precision trigonometry.
    try expectNumbers(integer + precise + [area] + line, "box", tolerance: 1e-5)
    var image = try Mat(rows: 12, cols: 12)
    try CV.ellipse(&image, box: box, color: Scalar(255), lineType: .line8)
    try CV.drawMarker(&image, position: Point(x: 3, y: 4), color: Scalar(45), markerType: .diamond, markerSize: 4)
    try expect(image, matches: "Generated/markers")
  }

  @Test func keypointsAndMatches() throws {
    let first = try KeyPoint(x: 2, y: 3, size: 6, angle: 45, response: 0.75, octave: 4, class_id: 9)
    let second = try KeyPoint(x: 3, y: 4, size: 6)
    let points = try KeyPoint.convert([first, second], keypointIndexes: [1, 0])
    let keys = try KeyPoint.convert(points, size: 2, response: 3, octave: 4, class_id: 5)
    let match = try DMatch(queryIdx: 3, trainIdx: 4, imgIdx: 5, distance: 0.25)
    let a = [first.pt.x, first.pt.y, first.size, first.angle, first.response].map(Double.init)
    let b = [first.octave, first.classID].map(Double.init)
    let c = try [KeyPoint.overlap(first, second), points[0].x, points[1].y, keys[0].pt.x, keys[1].size, keys[0].response]
    let d = [keys[1].octave, keys[0].class_id, match.queryIdx, match.trainIdx, match.imgIdx].map(Double.init)
    // KeyPoint.overlap returns a Float after circle intersection math.
    try expectNumbers(a + b + c.map(Double.init) + d + [Double(match.distance)], "keys", tolerance: 1e-6)
  }

  @Test func matricesInsideAnArray() throws {
    let channels = try Mat(rows: 3, cols: 4, channels: 3, elements: Array(repeating: [UInt8(10), 23, 45], count: 12).flatMap { $0 })
    let separated = try CV.split(channels)
    var copied = [separated[1], separated[0]]
    let saved = copied
    try CV.mixChannels([channels], dst: &copied, fromTo: [1, 1, 2, 0])
    try expect(CV.merge(copied), matches: "Generated/merged")
    #expect(try saved[0].elements(as: UInt8.self) == [UInt8](repeating: 23, count: 12))
    #expect(try saved[1].elements(as: UInt8.self) == [UInt8](repeating: 10, count: 12))
  }
}
