import LegoCV
import Testing

@Suite(.checksKeptArguments) struct RegionAndMapTests {
  @Test func connectivityChangesLabelsAreasAndCentroids() throws {
    let binary = try fixture("imgproc/islands")
    let plain = try CV.connectedComponents(binary)
    try expect(plain.labels, matches: "imgproc/defaultLabels")
    let four = try CV.connectedComponentsWithStats(binary, connectivity: 4, ltype: .uint16, ccltype: .wu)
    let eight = try CV.connectedComponentsWithStats(binary)
    for (name, components) in [("four", four), ("eight", eight)] {
      try expect(components.labels, matches: "imgproc/\(name)Labels")
      try expect(components.stats, matches: "imgproc/\(name)Stats")
      try expect(components.centroids, matches: "imgproc/\(name)Centers")
    }
    try expectNumbers([plain.result, four.result, eight.result].map(Double.init), "regions/counts")
    try expect(CV.distanceTransform(binary, distanceType: .l2, maskSize: .mask5), matches: "imgproc/euclidean")
    try expect(CV.distanceTransform(binary, distanceType: .l1, maskSize: .mask3, dstType: .uint8),
               matches: "imgproc/manhattan")
    #expect(throws: OpenCVError.self) { try CV.connectedComponents(binary, connectivity: 5) }
  }

  @Test func linkRunsAndOffsetContours() throws {
    let binary = try fixture("imgproc/islands")
    let runs = try CV.findContoursLinkRunsWithHierarchy(binary)
    try #require(runs.contours.count == runs.hierarchy.count)
    #expect(try CV.findContoursLinkRuns(binary) == runs.contours)
    var values: [Int] = []
    for (points, links) in zip(runs.contours, runs.hierarchy) {
      values.append(points.count)
      for p in points { values += [p.x, p.y] }
      values += [links.v0, links.v1, links.v2, links.v3]
    }
    try expectNumbers(values.map(Double.init), "regions/runs")
    let found = try CV.findContours(binary, mode: .tree, method: .approxSimple, offset: Point(x: -3, y: 7))
    var metrics: [Double] = []
    for contour in found.contours {
      let box = try CV.boundingRect(contour)
      metrics += try [CV.contourArea(contour), CV.arcLength(contour, closed: true)]
      metrics += [box.x, box.y, box.width, box.height].map(Double.init)
    }
    try expectNumbers(metrics, "regions/metrics")
    try expect(binary, matches: "imgproc/islands")
  }

  @Test func floodMaskBordersAndMarkers() throws {
    var image = try fixture("imgproc/islands"), mask = try fixture("imgproc/floodSeed")
    let before = mask
    let flags: FloodFillFlags = [.maskOnly, .fixedRange, FloodFillFlags(rawValue: 8 | (5 << 8))]
    let fill = try CV.floodFill(&image, mask: &mask, seedPoint: Point(x: 3, y: 2), newVal: Scalar(13), flags: flags)
    let rect = fill.rect
    try expectNumbers([fill.result, rect.x, rect.y, rect.width, rect.height].map(Double.init), "regions/flood")
    try expect(mask, matches: "imgproc/floodMask")
    try expect(before, matches: "imgproc/floodSeed")
    try expect(image, matches: "imgproc/islands")
    let color = try fixture("input/scene").region(rows: 7..<19, cols: 9..<28)
    var markers = try fixture("imgproc/markers")
    let saved = markers
    try CV.watershed(color, markers: &markers)
    try expect(markers, matches: "imgproc/basins")
    try expect(saved, matches: "imgproc/markers")
    #expect(throws: OpenCVError.self) { try CV.watershed(image, markers: &markers) }
  }

  @Test func grabCutChangesBothModelsAndTheMask() throws {
    let source = try fixture("imgproc/segmentation")
    var mask = Mat(), background = Mat(), foreground = Mat()
    try CV.setRNGSeed(511)
    try CV.grabCut(source, mask: &mask, rect: Rect(x: 5, y: 3, width: 12, height: 10),
                   bgdModel: &background, fgdModel: &foreground, iterCount: 1, mode: .initWithRect)
    try CV.setRNGSeed(0)
    try expect(mask, matches: "imgproc/segmented")
    // Gaussian model covariances subtract products of Double channel means squared.
    let rounding = Tolerance(maximum: 1e-10, share: 1)
    try expect(background, matches: "imgproc/backgroundModel", rounding)
    try expect(foreground, matches: "imgproc/foregroundModel", rounding)
  }

  @Test func lensModelsMapCoordinatesAndImageSizes() throws {
    let input = try fixture("input/scene").region(rows: 6..<18, cols: 7..<26)
    let k = try Mat(rows: 3, cols: 3, elements: [20.5, 0, 9.25, 0, 21.75, 5.5, 0, 0, 1])
    let target = try Mat(rows: 3, cols: 3, elements: [18.0, 0, 8.5, 0, 19.25, 4.5, 0, 0, 1])
    let coeffs = try Mat(rows: 1, cols: 5, elements: [0.12, -0.05, 0.004, -0.003, 0.006])
    let fisheye = try Mat(rows: 4, cols: 1, elements: [0.03, -0.012, 0.005, -0.0007])
    try expect(CV.undistort(input, cameraMatrix: k, distCoeffs: coeffs, newCameraMatrix: target),
               matches: "imgproc/undistorted")
    let maps = try CV.initUndistortRectifyMap(k, distCoeffs: coeffs, R: Mat(), newCameraMatrix: target,
                                              size: size(17, 10), m1type: MatType(.float32))
    // Lens polynomials and the inverse camera matrix round to Float at the map boundary.
    let rounding = Tolerance(maximum: 2e-6, share: 1)
    try expect(maps.map1, matches: "imgproc/mapX", rounding)
    try expect(maps.map2, matches: "imgproc/mapY", rounding)
    try expect(CV.remap(input, map1: maps.map1, map2: maps.map2, interpolation: .linear), matches: "imgproc/rectified")
    try expect(CV.fisheye.undistortImage(input, K: k, D: fisheye, knew: target, newSize: size(15, 11)),
               matches: "imgproc/fisheyeImage")
    #expect(throws: OpenCVError.self) { try CV.fisheye.undistortImage(input, K: k, D: coeffs) }
  }
}
