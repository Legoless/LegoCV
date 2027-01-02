import LegoCV
import Testing

@Suite(.checksKeptArguments) struct PointVectorTests {
  // Shape fitting, intersections and distances use Float coordinates and trigonometry.
  private let pointRounding = Tolerance(maximum: 2e-5, share: 1)
  private let points = [Point(x: 1, y: 2), Point(x: 9, y: 0), Point(x: 15, y: 4), Point(x: 8, y: 6),
                        Point(x: 13, y: 12), Point(x: 5, y: 14), Point(x: 0, y: 9)]
  private let subpixel = [Point2f(x: 1.25, y: 2.5), Point2f(x: 9, y: 0), Point2f(x: 15, y: 4.25),
                          Point2f(x: 8, y: 6), Point2f(x: 13, y: 12), Point2f(x: 5.5, y: 14), Point2f(x: 0, y: 9)]

  private func checkShapes(
    _ key: String, area: Double, length: Double, bounds: Rect, convex: Bool, hullConvex: Bool, distance: Double,
    match: Double, intersection: (result: Float, p12: Mat), circle: (center: Point2f, radius: Float),
    triangle: (result: Double, triangle: Mat), moments: Moments, fits: [RotatedRect]
  ) throws {
    let rect = [bounds.x, bounds.y, bounds.width, bounds.height].map(Double.init)
    let values = [area, length] + rect + [convex ? 1 : 0, hullConvex ? 1 : 0, distance, match, Double(intersection.result)]
    let disk = [circle.center.x, circle.center.y, circle.radius].map(Double.init)
    try expectNumbers(values + disk + [triangle.result, moments.m00, moments.m10, moments.m01],
                      "points/\(key)", tolerance: pointRounding.maximum)
    let boxes = fits.flatMap { [$0.center.x, $0.center.y, $0.size.width, $0.size.height, $0.angle] }
    try expectNumbers(boxes.map(Double.init), "points/\(key)Boxes", tolerance: pointRounding.maximum)
    try expect(intersection.p12, matches: "geometry/\(key)Intersection", pointRounding)
    try expect(triangle.triangle, matches: "geometry/\(key)Triangle", pointRounding)
  }

  @Test func integerContoursAndHulls() throws {
    let other = [Point(x: 4, y: 3), Point(x: 20, y: 2), Point(x: 17, y: 8), Point(x: 6, y: 11)]
    let hull = [6, 5, 4, 2, 1, 0].map { points[$0] }
    try checkShapes("integer", area: CV.contourArea(points, oriented: true), length: CV.arcLength(points, closed: false),
                    bounds: CV.boundingRect(points), convex: CV.isContourConvex(points), hullConvex: CV.isContourConvex(hull),
                    distance: CV.pointPolygonTest(points, pt: Point2f(x: 6.5, y: 4.25), measureDist: true),
                    match: CV.matchShapes(points, other, method: .i2, parameter: 0),
                    intersection: CV.intersectConvexConvex(hull, other, handleNested: false),
                    circle: CV.minEnclosingCircle(points),
                    triangle: CV.minEnclosingTriangle([points[0], points[2], points[5]]), moments: CV.moments(points),
                    fits: [CV.minAreaRect(points), CV.fitEllipse(points), CV.fitEllipseAMS(points), CV.fitEllipseDirect(points)])
    try expect(CV.approxPolyDP(points, epsilon: 3.8, closed: true), matches: "geometry/integerDP")
    try expect(CV.approxPolyN(points, nsides: 4), matches: "geometry/integerN")
    try expect(CV.convexHull(points, clockwise: true), matches: "geometry/integerHull")
    let reversed = Array(points.reversed())
    try expectNumbers([CV.contourArea(reversed), CV.contourArea(reversed, oriented: true)], "points/reversedArea")
    let defaultHull = try CV.convexHull(points)
    try expect(defaultHull, matches: "geometry/defaultHull")
    let indices = try CV.convexHull(points, returnPoints: false)
    try expect(CV.convexityDefects(points, convexhull: indices), matches: "Generated/geometry/defects")
    let ellipse = try RotatedRect(center: Point2f(x: 7, y: 8), size: Size2f(width: 11, height: 6), angle: 20)
    try expect(CV.getClosestEllipsePoints(ellipse, points: points), matches: "geometry/integerClosest", pointRounding)
    try expect(CV.fitLine(points, distType: .l2, param: 0, reps: 0.01, aeps: 0.02),
               matches: "geometry/integerLine", pointRounding)
    let color = Scalar(61, 93, 29)
    let pixels: [UInt8] = Array(repeating: [10, 30, 50], count: 18 * 24).flatMap { $0 }
    var canvas = try Mat(rows: 18, cols: 24, channels: 3, elements: pixels)
    var copy = canvas
    try CV.fillConvexPoly(&canvas, points: defaultHull, color: color)
    try CV.fillConvexPoly(&copy, points: hull, color: color)
    try expect(canvas, matches: "imgproc/hull")
    try expect(copy, matches: "imgproc/hull")
    var shifted = try Mat(rows: 11, cols: 13, channels: 3)
    try CV.fillConvexPoly(&shifted, points: defaultHull, color: color, shift: 1)
    try expect(shifted, matches: "imgproc/shiftedHull")
    #expect(throws: OpenCVError.self) { try CV.boundingRect([Point(x: Int.max, y: 0)]) }
  }

  @Test func contourDepthIncludesTheChildButNotTheGrandchild() throws {
    let nested = [
      [Point(x: 1, y: 1), Point(x: 20, y: 1), Point(x: 20, y: 14), Point(x: 1, y: 14)],
      [Point(x: 4, y: 3), Point(x: 17, y: 3), Point(x: 17, y: 11), Point(x: 4, y: 11)],
      [Point(x: 7, y: 5), Point(x: 12, y: 5), Point(x: 12, y: 8), Point(x: 7, y: 8)],
    ]
    let links = [Vec4i(-1, -1, 1, -1), Vec4i(-1, -1, 2, 0), Vec4i(-1, -1, -1, 1)]
    var outlines = try Mat(rows: 17, cols: 23)
    try CV.drawContours(&outlines, contours: nested, contourIdx: 0, color: Scalar(119),
                        hierarchy: links, maxLevel: 1, offset: Point(x: 1, y: 0))
    try expect(outlines, matches: "imgproc/firstChild")
  }

  @Test func fractionalContours() throws {
    let other = [Point2f(x: 4.5, y: 3), Point2f(x: 20, y: 2), Point2f(x: 17, y: 8.5), Point2f(x: 6, y: 11)]
    let hull = [6, 5, 4, 2, 1, 0].map { subpixel[$0] }
    let p = subpixel
    try checkShapes("float", area: CV.contourArea(p, oriented: true), length: CV.arcLength(p, closed: false),
                    bounds: CV.boundingRect(p), convex: CV.isContourConvex(p), hullConvex: CV.isContourConvex(hull),
                    distance: CV.pointPolygonTest(p, pt: Point2f(x: 6.5, y: 4.25), measureDist: true),
                    match: CV.matchShapes(p, other, method: .i2, parameter: 0),
                    intersection: CV.intersectConvexConvex(hull, other, handleNested: false),
                    circle: CV.minEnclosingCircle(p), triangle: CV.minEnclosingTriangle([p[0], p[2], p[5]]),
                    moments: CV.moments(p),
                    fits: [CV.minAreaRect(p), CV.fitEllipse(p), CV.fitEllipseAMS(p), CV.fitEllipseDirect(p)])
    try expect(CV.approxPolyDP(p, epsilon: 3.8, closed: true), matches: "geometry/floatDP")
    try expect(CV.approxPolyN(p, nsides: 4), matches: "geometry/floatN", pointRounding)
    try expect(CV.convexHull(p, clockwise: true), matches: "geometry/floatHull")
    let enclosure = try CV.minEnclosingConvexPolygon(p, k: 4)
    try expect(enclosure.polygon, matches: "geometry/floatEnclosing", pointRounding)
    // Multiplying Float coordinates to obtain the area adds one decimal place of error.
    try expectNumbers([enclosure.result], "points/polygon", tolerance: 1e-4)
    let ellipse = try RotatedRect(center: Point2f(x: 7, y: 8), size: Size2f(width: 11, height: 6), angle: 20)
    try expect(CV.getClosestEllipsePoints(ellipse, points: p), matches: "geometry/floatClosest", pointRounding)
    try expect(CV.fitLine(p, distType: .l2, param: 0, reps: 0.01, aeps: 0.02),
               matches: "geometry/floatLine", pointRounding)
    #expect(throws: OpenCVError.self) { try CV.minEnclosingConvexPolygon(p + [Point2f(x: .nan, y: 1)], k: 3) }
  }

  @Test func transformPointsAndFitMaps() throws {
    let map = try Mat(rows: 2, cols: 3, elements: [2.0, -1, 7, 1, 3, -5])
    try expect(CV.transform(points, m: map), matches: "core/integerTransform")
    try expect(CV.transform(subpixel, m: map), matches: "core/floatTransform")
    let perspective = try Mat(rows: 3, cols: 3, elements: [2.0, -1, 7, 1, 3, -5, 0.125, 0.25, 1])
    try expect(CV.perspectiveTransform(subpixel, m: perspective), matches: "core/floatPerspective", pointRounding)
    let precise = [Point2d(x: 2.125, y: 1.5), Point2d(x: -1.25, y: 3.25), Point2d(x: 15, y: 9.875)]
    // Homogeneous division and the SVD used to fit a homography round in Double.
    let rounding = Tolerance(maximum: 1e-11, share: 1)
    try expect(CV.perspectiveTransform(precise, m: perspective), matches: "core/doublePerspective", rounding)
    let src = [Point2f(x: 0, y: 0), Point2f(x: 4, y: 1), Point2f(x: 3, y: 5), Point2f(x: 0, y: 3)]
    let dst = [Point2f(x: 2, y: -1), Point2f(x: 7, y: 2), Point2f(x: 5, y: 9), Point2f(x: -1, y: 3)]
    try expect(CV.getPerspectiveTransform(src, dst: dst, solveMethod: .svd), matches: "Generated/geometry/perspective", rounding)
    try expect(CV.getAffineTransform(Array(src.prefix(3)), dst: Array(dst.prefix(3))),
               matches: "Generated/geometry/affine", rounding)
  }

  @Test func cornersAndPointSets() throws {
    let image = try fixture("input/corners")
    var corners = try CV.goodFeaturesToTrack(image, maxCorners: 8, qualityLevel: 0.04, minDistance: 7)
    let before = corners
    let xy = try before.elements(as: Float.self)
    var list = stride(from: 0, to: xy.count, by: 2).map { Point2f(x: xy[$0], y: xy[$0 + 1]) }
    let window = Size(width: 4, height: 3), zone = Size(width: -1, height: -1)
    let limits = TermCriteria(type: [.count, .eps], maxCount: 19, epsilon: 0.005)
    try CV.cornerSubPix(image, corners: &corners, winSize: window, zeroZone: zone, criteria: limits)
    try CV.cornerSubPix(image, corners: &list, winSize: window, zeroZone: zone, criteria: limits)
    try expect(before, matches: "imgproc/featureCorners")
    // Subpixel refinement iterates on Float gradients. Allow a few ulps at pixel 147.
    let rounding = Tolerance(maximum: 6e-5, share: 1)
    try expect(corners, matches: "imgproc/refinedCorners", rounding)
    let values = try Mat(rows: list.count, cols: 1, channels: 2, elements: list.flatMap { [$0.x, $0.y] })
    try expect(values, matches: "imgproc/refinedCorners", rounding)
    var excludedCenter = before
    try CV.cornerSubPix(image, corners: &excludedCenter, winSize: window,
                        zeroZone: Size(width: 1, height: 2), criteria: limits)
    try expect(excludedCenter, matches: "imgproc/refinedWithZone", rounding)

    let points = (1...5).map { Point(x: 4, y: $0) }
    let mat = try Mat(rows: 5, cols: 1, channels: 2, elements: points.flatMap { [Int32($0.x), Int32($0.y)] })
    let fromList = try CV.HoughLinesPointSet(points, linesMax: 2, threshold: 3, minRho: 0, maxRho: 12, rhoStep: 1,
                                             minTheta: 0, maxTheta: .pi, thetaStep: .pi / 90)
    let fromMat = try CV.HoughLinesPointSet(mat, linesMax: 2, threshold: 3, minRho: 0, maxRho: 12, rhoStep: 1,
                                            minTheta: 0, maxTheta: .pi, thetaStep: .pi / 90)
    let reference = try doubles(fixture("imgproc/pointLines"))
    for detected in [fromList, fromMat] {
      #expect(detected.flatMap { [$0.v0, $0.v1, $0.v2] } == reference)
    }
  }
}
