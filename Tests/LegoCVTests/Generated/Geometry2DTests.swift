import LegoCV
import Testing

@Suite(.checksKeptArguments) struct Geometry2DTests {
  // Contour intersections, trigonometric fits and Voronoi vertices use single precision.
  private let pointTolerance = Tolerance(maximum: 2e-5, share: 1)

  private func box(_ value: RotatedRect) -> [Double] {
    [value.center.x, value.center.y, value.size.width, value.size.height, value.angle].map(Double.init)
  }

  @Test(arguments: CameraRows.allCases)
  func contoursHullsAndDefects(_ rows: CameraRows) throws {
    let contour = try rows.geometry("contour")
    let other = try rows.geometry("other")
    try expect(CV.approxPolyDP(contour, epsilon: 3.8, closed: true), matches: "Generated/geometry/douglasPeucker")
    try expect(CV.approxPolyN(contour, nsides: 4), matches: "Generated/geometry/polygon")
    let vertices = try CV.convexHull(contour, clockwise: true)
    let indices = try CV.convexHull(contour, returnPoints: false)
    try expect(vertices, matches: "Generated/geometry/hull")
    try expect(indices, matches: "Generated/geometry/indices")
    let hull = try rows.input(vertices)
    try expect(CV.convexityDefects(contour, convexhull: rows.input(indices)), matches: "Generated/geometry/defects")
    let overlap = try CV.intersectConvexConvex(hull, other, handleNested: false)
    try expect(overlap.p12, matches: "Generated/geometry/overlap", pointTolerance)
    let bounds = try CV.boundingRect(contour)
    var shape = try [CV.isContourConvex(contour) ? 1.0 : 0, CV.isContourConvex(hull) ? 1.0 : 0,
                     CV.pointPolygonTest(contour, pt: Point2f(x: 6.5, y: 4.25), measureDist: true),
                     CV.arcLength(contour, closed: false), CV.contourArea(hull, oriented: true)]
    shape += [bounds.x, bounds.y, bounds.width, bounds.height].map(Double.init)
    shape += try [Double(overlap.result), CV.matchShapes(contour, other, method: .i2, parameter: 0)]
    try expectNumbers(shape, "geometry/shape", tolerance: pointTolerance.maximum)
  }

  @Test(arguments: CameraRows.allCases)
  func rawCentralAndNormalizedMoments(_ rows: CameraRows) throws {
    let m = try CV.moments(rows.geometry("contour"))
    // Central moments subtract large products. Fused multiply-add changes the low bits.
    try expectNumbers([m.m00, m.m10, m.m01, m.m20, m.m11, m.m02, m.m30, m.m21, m.m12, m.m03,
                       m.mu20, m.mu11, m.mu02, m.mu30, m.mu21, m.mu12, m.mu03,
                       m.nu20, m.nu11, m.nu02, m.nu30, m.nu21, m.nu12, m.nu03],
                      "geometry/moments", tolerance: 1e-9)
    try expect(CV.HuMoments(m), matches: "Generated/geometry/hu", Tolerance(maximum: 1e-13, share: 1))
  }

  @Test(arguments: CameraRows.allCases)
  func enclosingAndIntersectingShapes(_ rows: CameraRows) throws {
    let contour = try rows.geometry("contour")
    let rect = try CV.minAreaRect(contour)
    try expectNumbers(box(rect), "geometry/minBox", tolerance: pointTolerance.maximum)
    try expect(CV.boxPoints(rect), matches: "Generated/geometry/boxPoints", pointTolerance)
    let circle = try CV.minEnclosingCircle(contour)
    let triangle = try CV.minEnclosingTriangle(contour)
    let polygon = try CV.minEnclosingConvexPolygon(rows.geometry("points"), k: 4)
    // The first corner differs on x86_64. Permit only a cyclic change of starting vertex.
    let reference = try fixture("Generated/geometry/triangle")
    #expect(triangle.triangle.shape == reference.shape)
    #expect(triangle.triangle.channels == reference.channels)
    let actual = try triangle.triangle.elements(as: Float.self)
    let expected = try reference.elements(as: Float.self)
    try #require(actual.count == 6 && expected.count == 6)
    let sameTriangle = [0, 2, 4].contains { offset in
      actual.indices.allSatisfy { abs(actual[$0] - expected[($0 + offset) % 6]) <= Float(pointTolerance.maximum) }
    }
    #expect(sameTriangle)
    try expect(polygon.polygon, matches: "Generated/geometry/enclosing", pointTolerance)
    let second = try RotatedRect(center: Point2f(x: 15, y: 10), size: Size2f(width: 12, height: 7), angle: -23)
    let overlap = try CV.rotatedRectangleIntersection(rect, second)
    try expect(overlap.intersectingRegion, matches: "Generated/geometry/intersection", pointTolerance)
    let numbers = [circle.center.x, circle.center.y, circle.radius].map(Double.init)
    // An area multiplies two single-precision coordinates of magnitude about 15.
    try expectNumbers(numbers + [triangle.result, polygon.result, Double(overlap.result.rawValue)],
                      "geometry/enclosures", tolerance: 1e-4)
  }

  @Test(arguments: CameraRows.allCases)
  func ellipseAndLineFits(_ rows: CameraRows) throws {
    let contour = try rows.geometry("contour")
    // The fitted axes and angle are Float values after different eigensolvers.
    try expectNumbers(box(CV.fitEllipse(contour)), "geometry/ellipse", tolerance: pointTolerance.maximum)
    try expectNumbers(box(CV.fitEllipseAMS(contour)), "geometry/ams", tolerance: pointTolerance.maximum)
    try expectNumbers(box(CV.fitEllipseDirect(contour)), "geometry/direct", tolerance: pointTolerance.maximum)
    let ellipse = try RotatedRect(center: Point2f(x: 7, y: 8), size: Size2f(width: 11, height: 6), angle: 20)
    try expect(CV.getClosestEllipsePoints(ellipse, points: rows.geometry("points")),
               matches: "Generated/geometry/closest", pointTolerance)
    try expect(CV.fitLine(contour, distType: .l2, param: 0, reps: 0.01, aeps: 0.02),
               matches: "Generated/geometry/line", pointTolerance)
  }

  @Test(arguments: CameraRows.allCases)
  func affineAndPerspectiveMaps(_ rows: CameraRows) throws {
    let source = try Mat(rows: 4, cols: 2, elements: [Float(0), 0, 4, 1, 3, 5, 0, 3])
    let target = try Mat(rows: 4, cols: 2, elements: [Float(2), -1, 7, 2, 5, 9, -1, 3])
    let rotation = try CV.getRotationMatrix2D(Point2f(x: 7, y: 11), angle: 31.5, scale: 1.25)
    // The rotation uses sin/cos and the perspective map uses an SVD in double precision.
    let fit = Tolerance(maximum: 1e-11, share: 1)
    try expect(rotation, matches: "Generated/geometry/rotation", fit)
    try expect(CV.invertAffineTransform(rows.input(rotation)), matches: "Generated/geometry/inverse", fit)
    for channels in [1, 2] {
      let columns = 2 / channels
      let src = try rows.input(source.reshaped(to: [4, columns], channels: channels))
      let dst = try rows.input(target.reshaped(to: [4, columns], channels: channels))
      try expect(CV.getPerspectiveTransform(src, dst: dst, solveMethod: .svd), matches: "Generated/geometry/perspective", fit)
      try expect(CV.getAffineTransform(src.region(rows: 0..<3, cols: 0..<columns), dst: dst.region(rows: 0..<3, cols: 0..<columns)),
                 matches: "Generated/geometry/affine", fit)
    }
  }

  @Test func delaunayAndVoronoiTopology() throws {
    let bounds = Rect(x: 0, y: 0, width: 40, height: 35)
    let fractional = Rect2f(x: 0.5, y: 0.25, width: 42, height: 37)
    let anchor = Point2f(x: 3, y: 5)
    let grid = try Subdiv2D()
    let integer = try Subdiv2D(rect: bounds), floating = try Subdiv2D(rect2f: fractional)
    try grid.initDelaunay(fractional)
    let initial = try grid.insert(anchor)
    try grid.initDelaunay(bounds)
    let id = try grid.insert(anchor)
    try grid.insert([Point2f(x: 16, y: 3), Point2f(x: 28, y: 10), Point2f(x: 17, y: 26),
                     Point2f(x: 6, y: 19), Point2f(x: 13, y: 11)])
    let location = try grid.locate(Point2f(x: 12, y: 8))
    let edge = location.edge
    let nearest = try grid.findNearest(Point2f(x: 14, y: 12))
    let vertex = try grid.getVertex(id)
    let origin = try grid.edgeOrg(edge), target = try grid.edgeDst(edge)
    let topology = try [initial, integer.insert(anchor), floating.insert(anchor), id, location.result.rawValue,
                        edge, location.vertex, nearest.result, vertex.firstEdge, grid.getEdge(edge, nextEdgeType: .nextAroundLeft),
                        grid.nextEdge(edge), grid.rotateEdge(edge, rotate: 3), grid.symEdge(edge), origin.result, target.result]
    try expectNumbers(topology.map(Double.init), "geometry/topology")
    let positions = [nearest.nearestPt, vertex.result, origin.orgpt, target.dstpt]
    try expectNumbers(positions.flatMap { [Double($0.x), Double($0.y)] }, "geometry/vertices")
    let edges = try grid.getEdgeList().flatMap { [$0.v0, $0.v1, $0.v2, $0.v3] }
    let faces = try grid.getTriangleList().flatMap { [$0.v0, $0.v1, $0.v2, $0.v3, $0.v4, $0.v5] }
    #expect(try edges == fixture("Generated/geometry/edges").elements(as: Float.self))
    #expect(try grid.getLeadingEdgeList() == fixture("Generated/geometry/leading").elements(as: Int32.self).map(Int.init))
    #expect(try faces == fixture("Generated/geometry/triangles").elements(as: Float.self))
    let (facets, centers) = try grid.getVoronoiFacetList([id, nearest.result])
    var values = [Double(facets.count), Double(centers.count)]
    for facet in facets {
      values.append(Double(facet.count))
      for p in facet { values += [Double(p.x), Double(p.y)] }
    }
    for p in centers { values += [Double(p.x), Double(p.y)] }
    try expectNumbers(values, "geometry/facets", tolerance: pointTolerance.maximum)
  }

  @Test func spanningTreeAndPointNeighborhoods() throws {
    let edges = [MSTEdge(source: 0, target: 1, weight: 4.5), MSTEdge(source: 1, target: 2, weight: -1),
                 MSTEdge(source: 0, target: 2, weight: 2), MSTEdge(source: 2, target: 3, weight: 7),
                 MSTEdge(source: 1, target: 3, weight: 3), MSTEdge(source: 1, target: 3, weight: 6)]
    let tree = try CV.buildMST(4, inputEdges: edges, algorithm: .prim, root: 2)
    var values = [tree.result ? 1.0 : 0]
    for e in tree.resultingEdges { values += [Double(e.source), Double(e.target), e.weight] }
    try expectNumbers(values, "geometry/tree")
    let cloud = try Mat(rows: 5, cols: 3, elements: [Float(0), 0, 1, 2, 0, 1, 0, 3, 1, 1, 2, 1, 4, 1, 1])
    let neighbors = try (0..<5).map { i in
      try Mat(rows: 1, cols: 4, elements: (0..<4).map { Int32((i + $0) % 5) })
    }
    let surface = try CV.normalEstimate(cloud, nnIdx: neighbors)
    try expect(surface.normals, matches: "Generated/geometry/normals")
    try expect(surface.curvatures, matches: "Generated/geometry/curvature")
    #expect(throws: OpenCVError.self) { try CV.normalEstimate(cloud, nnIdx: [neighbors[0]]) }
    #expect(throws: OpenCVError.self) { try CV.buildMST(4, inputEdges: edges, algorithm: .other(4321)) }
  }

  @Test func namedEnumerationValues() throws {
    let values = [MatrixType.sparse.rawValue, VariableType.se3.rawValue, MSTAlgorithm.kruskal.rawValue,
                  SacMethod.ransac.rawValue, SacModelType.sphere.rawValue, DistanceTypes.huber.rawValue,
                  Subdiv2D.EdgeType.nextAroundLeft.rawValue, RobustEstimationMethod.ransac.rawValue,
                  SolvePnPMethod.epnp.rawValue, FundamentalMatMethod.fm8point.rawValue]
    let usac: [RobustEstimationMethod] = [
      .usacDefault, .usacParallel, .usacFm8pts, .usacFast, .usacAccurate, .usacProsac, .usacMagsac
    ]
    try expectNumbers((values + usac.map(\.rawValue)).map(Double.init), "geometry/enums")
    for method in usac { #expect(RobustEstimationMethod(rawValue: method.rawValue) == method) }
    #expect(MatrixType(rawValue: values[0]) == .sparse)
    #expect(VariableType(rawValue: values[1]) == .se3)
    #expect(MSTAlgorithm(rawValue: values[2]) == .kruskal)
    #expect(SacMethod(rawValue: values[3]) == .ransac)
    #expect(SacModelType(rawValue: values[4]) == .sphere)
    #expect(DistanceTypes(rawValue: values[5]) == .huber)
    #expect(Subdiv2D.EdgeType(rawValue: values[6]) == .nextAroundLeft)
    #expect(RobustEstimationMethod(rawValue: values[7]) == .ransac)
    #expect(SolvePnPMethod(rawValue: values[8]) == .epnp)
    #expect(FundamentalMatMethod(rawValue: values[9]) == .fm8point)
  }

  @Test func optimizationCasesAndSolverCount() throws {
    let polish: [PolishingMethod] = [.none, .leastSquares, .magsac, .covariance]
    let local: [LocalOptimMethod] = [.none, .inner, .innerAndIterative, .graphCut]
    let native = try fixture("Generated/geometry/optimization").elements(as: Double.self).map(Int.init)
    #expect(polish.map(\.rawValue) == Array(native[0..<4]))
    #expect(local.map(\.rawValue) == Array(native[4..<8]))
    #expect(SolvePnPMethod(rawValue: native[8]) == .other(native[8]))
  }

  @Test func invalidContoursTransformsAndSubdivision() throws {
    let short = try Mat(rows: 3, cols: 2, depth: .float32)
    let wrong = try Mat(rows: 4, cols: 2, depth: .float64)
    #expect(throws: OpenCVError.self) { try CV.fitEllipse(short) }
    #expect(throws: OpenCVError.self) { try CV.minEnclosingConvexPolygon(short, k: 4) }
    #expect(throws: OpenCVError.self) { try CV.minEnclosingConvexPolygon(wrong, k: 3) }
    #expect(throws: OpenCVError.self) { try CV.minEnclosingConvexPolygon(short, k: 2) }
    let invalid = try Mat(rows: 4, cols: 2, elements: [Float(0), 0, 0, 1, 1, 1, 1, .nan])
    #expect(throws: OpenCVError.self) { try CV.minEnclosingConvexPolygon(invalid, k: 3) }
    #expect(throws: OpenCVError.self) { try CV.convexHull(wrong) }
    #expect(throws: OpenCVError.self) { try CV.getPerspectiveTransform(short, dst: short) }
    let grid = try Subdiv2D(rect: Rect(width: 10, height: 20))
    #expect(throws: OpenCVError.self) { try grid.insert(Point2f(x: 15, y: 3)) }
  }
}
