import LegoCV
import Testing

@Suite(.checksKeptArguments) struct DetectorTests {
  private func edges(_ image: Mat) throws -> (mask: Mat, dx: Mat, dy: Mat) {
    try (CV.Canny(image, threshold1: 27, threshold2: 91),
         CV.Sobel(image, ddepth: .float32, dx: 1, dy: 0),
         CV.Sobel(image, ddepth: .float32, dx: 0, dy: 1))
  }

  @Test func templateAndPrecomputedEdgesUseTheSpecifiedCenter() throws {
    let patch = try fixture("imgproc/template"), image = try fixture("imgproc/templateScene")
    let detector = try CV.createGeneralizedHoughBallard()
    #expect(throws: OpenCVError.self) { try detector.detect(image) }
    try detector.setCannyLowThresh(27)
    try detector.setCannyHighThresh(91)
    try detector.setMinDist(6.5)
    try detector.setDp(1.5)
    try detector.setMaxBufferSize(123)
    try detector.setLevels(64)
    try detector.setVotesThreshold(21)
    try expectNumbers([Double(detector.getCannyLowThresh()), Double(detector.getCannyHighThresh()), detector.getMinDist(),
                       detector.getDp(), Double(detector.getMaxBufferSize()), Double(detector.getLevels()),
                       Double(detector.getVotesThreshold())], "detectors/ballard")
    try detector.setTemplate(patch, templCenter: Point(x: 10, y: 8))
    let first = try detector.detect(image)
    let template = try edges(patch), scene = try edges(image)
    try detector.setTemplate(template.mask, dx: template.dx, dy: template.dy, templCenter: Point(x: 7, y: 6))
    let second = try detector.detect(scene.mask, dx: scene.dx, dy: scene.dy)
    try expect(first.positions, matches: "imgproc/positions")
    try expect(first.votes, matches: "imgproc/votes")
    try expect(second.positions, matches: "imgproc/edgePositions")
    try expect(second.votes, matches: "imgproc/edgeVotes")
    let blank = try detector.detect(Mat(rows: 51, cols: 79))
    #expect(blank.positions.isEmpty && blank.votes.isEmpty)
    #expect(throws: OpenCVError.self) { try detector.setTemplate(patch, dx: patch, dy: template.dy) }
  }

  @Test func orientationScaleAndPositionVotes() throws {
    let guil = try CV.createGeneralizedHoughGuil()
    try guil.setMaxBufferSize(211)
    try guil.setMinDist(5.5)
    try guil.setLevels(36)
    try guil.setXi(90)
    try guil.setAngleEpsilon(1.5)
    try guil.setMinAngle(0)
    try guil.setMaxAngle(34)
    try guil.setAngleStep(3.5)
    try guil.setAngleThresh(9)
    try guil.setMinScale(0.75)
    try guil.setMaxScale(1.25)
    try guil.setScaleStep(0.125)
    try guil.setScaleThresh(13)
    try guil.setPosThresh(25)
    let options = try [Double(guil.getMaxBufferSize()), guil.getMinDist(), Double(guil.getLevels()), guil.getXi()]
    let angles = try [guil.getAngleEpsilon(), guil.getMinAngle(), guil.getMaxAngle(), guil.getAngleStep(),
                      Double(guil.getAngleThresh())]
    let scales = try [guil.getMinScale(), guil.getMaxScale(), guil.getScaleStep(),
                      Double(guil.getScaleThresh()), Double(guil.getPosThresh())]
    try expectNumbers(options + angles + scales, "detectors/guil")
    try guil.setTemplate(fixture("imgproc/template"))
    let matches = try guil.detect(fixture("imgproc/templateScene"))
    try expect(matches.positions, matches: "imgproc/guilPositions")
    try expect(matches.votes, matches: "imgproc/guilVotes")
    try guil.setAngleStep(0)
    #expect(throws: OpenCVError.self) { try guil.detect(fixture("imgproc/templateScene")) }
  }

  @Test func linesAndCirclesWithAndWithoutScores() throws {
    let image = try fixture("imgproc/straight")
    let segments = try CV.HoughLinesP(image, rho: 1, theta: .pi / 180, threshold: 17, minLineLength: 15, maxLineGap: 2)
    let endpoints = segments.flatMap { [$0.v0, $0.v1, $0.v2, $0.v3] }.map(Double.init)
    #expect(try endpoints == doubles(fixture("imgproc/segments")))
    let lines = try CV.HoughLines(image, rho: 1, theta: .pi / 180, threshold: 23)
    let voted = try CV.HoughLinesWithAccumulator(image, rho: 1, theta: .pi / 180, threshold: 23)
    #expect(try lines.flatMap { [$0.v0, $0.v1] } == fixture("imgproc/lines").elements(as: Float.self))
    #expect(try voted.flatMap { [$0.v0, $0.v1, $0.v2] } == fixture("imgproc/scoredLines").elements(as: Float.self))
    let ring = try fixture("imgproc/ring")
    let circles = try CV.HoughCircles(ring, method: .gradient, dp: 1, minDist: 25, param1: 95,
                                       param2: 12, minRadius: 10, maxRadius: 20)
    let scored = try CV.HoughCirclesWithAccumulator(ring, method: .gradient, dp: 1, minDist: 25,
                                                    param1: 95, param2: 12, minRadius: 10, maxRadius: 20)
    #expect(try circles.flatMap { [$0.v0, $0.v1, $0.v2] } == fixture("imgproc/circles").elements(as: Float.self))
    let values = scored.flatMap { [$0.v0, $0.v1, $0.v2, $0.v3] }
    #expect(try values == fixture("imgproc/scoredCircles").elements(as: Float.self))
    try expect(image, matches: "imgproc/straight")
    try expect(ring, matches: "imgproc/ring")
  }

  @Test func segmentGeometryPrecisionAndSignificance() throws {
    let detector = try CV.createLineSegmentDetector(refine: .adv, scale: 1, nBins: 512)
    let result = try detector.detect(fixture("imgproc/straight"))
    let values = result.lines.flatMap { [$0.v0, $0.v1, $0.v2, $0.v3] }
    let endpoints = try Mat(shape: [result.lines.count], channels: 4, elements: values)
    // Endpoint fitting uses Float angles and positions. Allow a few ulps at the far endpoint.
    try expect(endpoints, matches: "imgproc/endpoints", Tolerance(maximum: 1.5e-5, share: 1))
    // Width and significance use Double projections and logarithms.
    try expectNumbers(result.width, "detectors/width", tolerance: 1e-11)
    try expectNumbers(result.prec, "detectors/precision")
    try expectNumbers(result.nfa, "detectors/significance", tolerance: 1e-11)
    #expect(throws: OpenCVError.self) { try detector.detect(fixture("input/scene")) }
  }
}
