import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct GeneratedImageTests {
  @Test func standardOperationsAndReuse() throws {
    let source = try fixture("input/scene")
    // Different CPUs use different fixed-point colour coefficients and interpolation weights.
    try expect(CV.cvtColor(source, code: .bgr2gray), matches: "imgproc/cvtColor-bgr2gray", .rounding)
    try expect(CV.resize(source, dsize: Size(width: 33, height: 25), interpolation: .linear),
               matches: "imgproc/resize-linear", .rounding)
    try expect(CV.GaussianBlur(source, ksize: Size(width: 5, height: 5), sigmaX: 1.2,
                               borderType: .default, hint: .default), matches: "imgproc/GaussianBlur-5x5", .rounding)
    let gray = try fixture("imgproc/cvtColor-bgr2gray")
    try expect(CV.Canny(gray, threshold1: 50, threshold2: 150), matches: "imgproc/Canny")
    var dst = try Mat(rows: gray.rows, cols: gray.cols)
    let pixels = address(dst)
    try CV.cvtColor(source, code: .bgr2gray, into: &dst)
    #expect(address(dst) == pixels)
    try expect(dst, matches: "imgproc/cvtColor-bgr2gray", .rounding)
    let copy = dst
    try CV.Canny(gray, threshold1: 50, threshold2: 150, into: &dst)
    #expect(address(dst) != address(copy))
    try expect(copy, matches: "imgproc/cvtColor-bgr2gray", .rounding)
    try expect(dst, matches: "imgproc/Canny")
    var aliased = source
    try CV.cvtColor(aliased, code: .bgr2rgb, into: &aliased)
    try expect(aliased, matches: "imgproc/cvtColor-bgr2rgb")
    try expect(source, matches: "input/scene")
  }

  @Test func filtersAndCppDefaults() throws {
    let input = try fixture("Generated/input")
    try expect(CV.rotate(input, rotateCode: .rotate90Clockwise), matches: "Generated/rotate")
    let kernel = try CV.getStructuringElement(.cross, ksize: Size(width: 3, height: 3))
    try expect(kernel, matches: "Generated/kernel")
    try expect(CV.erode(input, kernel: kernel), matches: "Generated/erode")
    try expect(CV.morphologyEx(input, op: .gradient, kernel: kernel, borderValue: Scalar(23)),
               matches: "Generated/morphology")
    let params = Filter2DParams(borderType: .replicate, ddepth: .float32)
    try expect(CV.filter2D(input, kernel: kernel, params: params), matches: "Generated/filter")
    try expect(CV.filter2D(input, ddepth: .float32, kernel: kernel, borderType: .replicate),
               matches: "Generated/filter")
    var gaussian = Mat()
    try CV.getGaussianKernel(5, sigma: 1.5, into: &gaussian)
    let before = address(gaussian)
    try CV.getGaussianKernel(5, sigma: 1.5, into: &gaussian)
    #expect(address(gaussian) == before)
    // The exponential in the kernel can differ by an ulp between math libraries.
    try expect(gaussian, matches: "Generated/gaussian", Tolerance(maximum: 1e-14, share: 1))
    try expect(CV.adaptiveThreshold(input, maxValue: 255, adaptiveMethod: .meanC, thresholdType: .binaryInv,
                                    blockSize: 3, C: 1), matches: "Generated/adaptive")
    try expect(CV.applyColorMap(input, colormap: .jet), matches: "Generated/map")
  }

  @Test func uniqueOutputBuffersDoNotGetCopied() throws {
    let source = try fixture("input/scene")
    let splitBuffers = try allocations { _ = try CV.split(source) }
    #expect(splitBuffers == source.channels)
    let kernelBuffers = try allocations { _ = try CV.getGaussianKernel(5, sigma: 1.5) }
    #expect(kernelBuffers == 1)
  }

  @Test func channelsAndMultipleDestinations() throws {
    let fg = try Mat(rows: 2, cols: 2, channels: 4, elements: Array(repeating: [UInt8(12), 24, 36, 100], count: 4).flatMap { $0 })
    let bg = try Mat(rows: 2, cols: 2, channels: 3, elements: Array(repeating: [UInt8(125), 19, 42], count: 4).flatMap { $0 })
    try expect(CV.alphaComposite(fg, background: bg, op: .over), matches: "Generated/alpha")
    let x = try Mat(rows: 2, cols: 2, elements: [Float(0), 0.5, 1.25, 2])
    let y = try Mat(rows: 2, cols: 2, elements: [Float(0), 1, 2.5, 3])
    let type = MatType(.int16, channels: 2)
    var (first, second) = try CV.convertMaps(x, y, dstmap1type: type)
    try expect(first, matches: "Generated/map1")
    try expect(second, matches: "Generated/map2")
    let addresses = (address(first), address(second))
    try CV.convertMaps(x, y, dstmap1type: type, into: &first, dstmap2: &second)
    #expect(address(first) == addresses.0)
    #expect(address(second) == addresses.1)
    #expect(throws: OpenCVError.self) { try CV.convertMaps(x, y, dstmap1type: MatType(.int16, channels: 0)) }
  }

  @Test func vectorAndScalarDestinationsTakeTheResultShape() throws {
    let x = try Mat(rows: 2, cols: 2, elements: [Float(0), 0.5, 1.25, 2])
    let y = try Mat(rows: 2, cols: 2, elements: [Float(0), 1, 2.5, 3])
    var vector = try Mat(shape: [4], depth: .int16, channels: 2)
    var scalar = try Mat(shape: [], depth: .float64)
    try CV.convertMaps(x, y, dstmap1type: MatType(.int16, channels: 2), into: &vector, dstmap2: &scalar)
    try expect(vector, matches: "Generated/map1")
    try expect(scalar, matches: "Generated/map2")
  }

  @Test func histogramsAndScalarResults() throws {
    let input = try fixture("Generated/input")
    let binary = try CV.threshold(input, thresh: 45, maxval: 255, type: .binary)
    try expect(binary.dst, matches: "Generated/binary")
    var dst = Mat()
    let level = try CV.threshold(input, thresh: 45, maxval: 255, type: .binary, into: &dst)
    #expect(level == binary.result)
    try expect(dst, matches: "Generated/binary")
    try expect(CV.copyTo(input, mask: nil), matches: "Generated/input")
    var unmasked = Mat()
    _ = try CV.thresholdWithMask(input, dst: &unmasked, mask: nil, thresh: 45, maxval: 255, type: .binary)
    try expect(unmasked, matches: "Generated/binary")
    let hist = try CV.calcHist([input], channels: [0], mask: nil, histSize: [8], ranges: [0, 256])
    try expect(hist, matches: "Generated/hist")
    try CV.calcHist([input], channels: [0], histSize: [8], ranges: [0, 256], into: &dst)
    try expect(dst, matches: "Generated/hist")
    try expect(CV.calcBackProject([input], channels: [0], hist: hist, ranges: [0, 256], scale: 1),
               matches: "Generated/backProjection")
    let intersection = try CV.compareHist(hist, hist, method: .intersect)
    let template = try input.region(rows: 3..<8, cols: 2..<6)
    let scores = try CV.matchTemplate(input, templ: template, method: .sqdiff)
    let best = try CV.minMaxLoc(scores).minLoc
    let floating = try Mat(rows: input.rows, cols: input.cols, elements: doubles(input))
    let shift = try CV.phaseCorrelate(floating, floating)
    // The phase correlation uses the platform's FFT implementation.
    try expectNumbers([level, intersection, Double(best.x), Double(best.y), shift.result.x, shift.result.y, shift.response],
                      "scores", tolerance: 1e-9)
  }

  @Test func nestedContoursAndInoutMatrices() throws {
    var image = try Mat(rows: 16, cols: 16)
    let polygons = [
      [Point(x: 2, y: 2), Point(x: 8, y: 2), Point(x: 8, y: 8), Point(x: 2, y: 8)],
      [Point(x: 10, y: 10), Point(x: 14, y: 10), Point(x: 10, y: 14)]
    ]
    try CV.fillPoly(&image, pts: polygons, color: Scalar(255))
    try expect(image, matches: "Generated/polygons")
    let saved = image
    let found = try CV.findContours(image, mode: .tree, method: .approxSimple)
    try #require(found.contours.count == found.hierarchy.count)
    var points = [Int]()
    for (polygon, h) in zip(found.contours, found.hierarchy) {
      points.append(polygon.count)
      for p in polygon { points += [p.x, p.y] }
      points += [h.v0, h.v1, h.v2, h.v3]
    }
    try expectNumbers(points.map(Double.init), "contours")
    var outlines = try Mat(rows: 16, cols: 16)
    try CV.drawContours(&outlines, contours: found.contours, contourIdx: -1, color: Scalar(100), hierarchy: found.hierarchy)
    try expect(outlines, matches: "Generated/outlines")
    let runs = try CV.findContoursLinkRunsWithHierarchy(image)
    #expect(try CV.findContoursLinkRuns(image) == runs.contours)
    let components = try CV.connectedComponents(image, connectivity: 8, ltype: .int32, ccltype: .wu)
    try expect(components.labels, matches: "Generated/labels")
    let distances = try CV.distanceTransformWithLabels(image, distanceType: .l1, maskSize: .mask3, labelType: .ccomp)
    try expect(distances.dst, matches: "Generated/distance")
    try expect(distances.labels, matches: "Generated/distanceLabels")
    var mask = Mat()
    let fill = try CV.floodFill(&image, mask: &mask, seedPoint: Point(x: 3, y: 3), newVal: Scalar(44), flags: .fixedRange)
    let rect = fill.rect
    try expectNumbers([components.result, fill.result, rect.x, rect.y, rect.width, rect.height].map(Double.init), "components")
    try expect(image, matches: "Generated/fill")
    try expect(saved, matches: "Generated/polygons")
    var background = Mat(), foreground = Mat(), segmentation = Mat()
    try CV.grabCut(fixture("input/scene"), mask: &segmentation, rect: Rect(x: 20, y: 10, width: 18, height: 19),
                   bgdModel: &background, fgdModel: &foreground, iterCount: 0, mode: .initWithRect)
    try expect(segmentation.region(rows: 8..<32, cols: 18..<42), matches: "Generated/grab")
  }

  @Test func vectorShapesAndOptionalFloatReference() throws {
    let empty = try Mat(rows: 32, cols: 32)
    var image = empty
    try CV.line(&image, pt1: Point(x: 5, y: 1), pt2: Point(x: 5, y: 30), color: Scalar(255))
    let lines = try CV.HoughLines(image, rho: 1, theta: .pi / 180, threshold: 24)
    let votes = try CV.HoughLinesWithAccumulator(image, rho: 1, theta: .pi / 180, threshold: 24)
    let points = (1...5).map { Point2f(x: 4, y: Float($0)) }
    let sets = try CV.HoughLinesPointSet(points, linesMax: 2, threshold: 3, minRho: 0, maxRho: 12, rhoStep: 1,
                                         minTheta: 0, maxTheta: .pi, thetaStep: .pi / 90)
    let line = try #require(lines.first)
    let vote = try #require(votes.first)
    let set = try #require(sets.first)
    let a = [Double(lines.count), Double(line.v0), Double(line.v1)]
    let b = [Double(votes.count), Double(vote.v0), Double(vote.v1), Double(vote.v2)]
    try expectNumbers(a + b + [Double(sets.count), set.v0, set.v1, set.v2], "hough")
    let circles = try CV.HoughCircles(empty, method: .gradient, dp: 1, minDist: 4)
    let scored = try CV.HoughCirclesWithAccumulator(empty, method: .gradient, dp: 1, minDist: 4)
    let lhs = try Mat(rows: 2, cols: 2, elements: [Float(0.5), 0, 0.5, 4])
    let rhs = try Mat(rows: 2, cols: 2, elements: [Float(0.5), 2, 0.5, 5])
    var bound: Float = 10
    let emd = try CV.EMD(lhs, rhs, distType: .l1, lowerBound: &bound)
    try expect(emd.flow, matches: "Generated/flow")
    #expect(try CV.EMD(lhs, rhs, distType: .l1).result == emd.result)
    let distances = [Double(emd.result), Double(bound), Double(DistanceTypes.l1.rawValue)]
    try expectNumbers([Double(circles.count), Double(scored.count)] + distances, "vectors")
  }

  @Test func rawValuesAliasesAndCheckedNarrowing() throws {
    let unknown = ColorConversionCodes(rawValue: 1_000_000)
    #expect(unknown == .other(1_000_000))
    #expect(unknown.rawValue == 1_000_000)
    #expect(ColorConversionCodes.rgb2bgr == .bgr2rgb)
    #expect(BorderTypes.default == .reflect101)
    let image = try fixture("input/scene")
    var destination = image
    #expect(throws: OpenCVError.self) { try CV.cvtColor(image, code: unknown, into: &destination) }
    try expect(destination, matches: "input/scene")
    #expect(throws: OpenCVError.self) { try CV.cvtColor(image, code: .other(Int.max)) }
    #expect(throws: OpenCVError.self) { try CV.resize(image, dsize: Size(width: Int.max, height: 2)) }
    #expect(throws: OpenCVError.self) { try CV.transpose(image, order: [0, Int.max]) }
  }
}
