import LegoCV
import Testing

@Suite(.checksKeptArguments) struct ColorCheckerTests {
  private typealias Checker = CV.mcc.CChecker
  private typealias Detector = CV.mcc.CCheckerDetector
  private typealias Parameters = CV.mcc.DetectorParametersMCC

  private func settings(_ p: Parameters, _ name: String) throws {
    let limits = [Double(p.adaptiveThreshWinSizeMin), Double(p.adaptiveThreshWinSizeMax),
                  Double(p.adaptiveThreshWinSizeStep), p.adaptiveThreshConstant, p.minContoursAreaRate,
                  p.minContoursArea, p.confidenceThreshold, p.minContourSolidity, p.findCandidatesApproxPolyDPEpsMultiplier]
    let sizes = [Double(p.borderWidth), Double(p.b0factor), Double(p.maxError), Double(p.minContourPointsAllowed),
                 Double(p.minContourLengthAllowed), Double(p.minInterContourDistance), Double(p.minInterCheckerDistance),
                 Double(p.minImageSize), Double(p.minGroupSize)]
    try expectNumbers(limits + sizes, "checker/" + name)
  }

  private func check(_ checker: Checker, _ name: String) throws {
    let center = try checker.getCenter()
    let info = try [Double(checker.getTarget().rawValue), Double(checker.getCost()), Double(center.x), Double(center.y)]
    let box = try checker.getBox().flatMap { [Double($0.x), Double($0.y)] }
    let cells = try checker.getColorCharts().flatMap { [Double($0.x), Double($0.y)] }
    // Perspective fitting and projection round Float coordinates at each step.
    try expectNumbers(info + box, "checker/" + name, tolerance: 1e-4)
    try expectNumbers(cells, "checker/\(name)Cells", tolerance: 1e-4)
    // The full statistics include standard deviations computed by subtracting
    // nearly equal sums. SIMD changes the residual for a solid-color patch.
    let spread = Tolerance(maximum: 2e-6, share: 0.2)
    try expect(checker.getChartsRGB(), matches: "checker/\(name)RGB", spread)
    try expect(checker.getChartsRGB(getStats: false), matches: "checker/\(name)Means")
    try expect(checker.getChartsYCbCr(), matches: "checker/\(name)YCbCr", spread)
  }

  @Test func explicitChartGeometryAndColorProfiles() throws {
    let checker = try Checker.create()
    try checker.setTarget(.vinyl18)
    try checker.setBox([Point2f(x: 17.75, y: 19.5), Point2f(x: 143.25, y: 18.75),
                        Point2f(x: 142.125, y: 97.75), Point2f(x: 18.25, y: 99.5)])
    try checker.setCenter(Point2f(x: 80.25, y: 58.5))
    try checker.setCost(0.125)
    var rgb = try Mat(rows: 54, cols: 5, elements: (0..<270).map { 9 + Double($0) * 0.5 })
    var ycbcr = try Mat(rows: 54, cols: 5, elements: (0..<270).map { 211 - Double($0) * 0.25 })
    try checker.setChartsRGB(rgb)
    try checker.setChartsYCbCr(ycbcr)
    try CV.setIdentity(&rgb)
    try CV.setIdentity(&ycbcr)
    try check(checker, "manual")
    var drawing = try Mat(rows: 120, cols: 168, channels: 3)
    try Detector.create().draw([checker], img: &drawing, color: Scalar(37, 178, 215), thickness: 1)
    try expect(drawing, matches: "checker/drawing")
  }

  @Test func fullImageRegionAndNeuralFallback() throws {
    let detector = try Detector.create()
    var state = try [Double(detector.getColorChartType().rawValue), detector.getUseDnnModel() ? 1.0 : 0,
                     detector.getBestColorChecker() == nil ? 0 : 1]
    try expectMediaEnums([CV.mcc.ColorChart.mcc24, CV.mcc.ColorChart.sg140, CV.mcc.ColorChart.vinyl18], "checker/charts")
    try detector.setColorChartType(.vinyl18)
    state.append(try Double(detector.getColorChartType().rawValue))
    try expect(detector.getRefColors(), matches: "checker/vinyl")
    try detector.setColorChartType(.mcc24)
    try expect(detector.getRefColors(), matches: "checker/colors")
    let image = try fixture("checker/chart")
    var params = try Parameters()
    try settings(params, "defaults")
    params.minImageSize = 140
    params.adaptiveThreshWinSizeMax = 23
    params.adaptiveThreshWinSizeStep = 12
    try detector.setDetectionParams(params)
    try settings(detector.getDetectionParams(), "settings")
    state.append(try detector.process(image, nc: 2) ? 1 : 0)
    state.append(try Double(detector.getListColorChecker().count))
    let best = try #require(try detector.getBestColorChecker())
    try check(best, "detected")
    let region = Rect(x: 8, y: 5, width: 346, height: 247)
    state.append(try detector.process(image, regionsOfInterest: [region], nc: 1) ? 1 : 0)
    let inRegion = try #require(try detector.getListColorChecker().first)
    try check(inRegion, "region")
    let blank = try Mat(rows: image.rows, cols: image.cols, channels: 3)
    state.append(try detector.process(blank) ? 1 : 0)
    state.append(try detector.getBestColorChecker() == nil ? 0 : 1)
    state.append(try Double(detector.getListColorChecker().count))
    try check(best, "detected")
    let bytes = try fixture("models/checker").elements(as: UInt8.self)
    let model = try Detector.create(CV.dnn.readNetFromONNX(bytes))
    try model.setDetectionParams(params)
    try model.setUseDnnModel(true)
    state.append(try model.getUseDnnModel() ? 1 : 0)
    state.append(try model.process(image) ? 1 : 0)
    try check(#require(try model.getBestColorChecker()), "fallback")
    try model.setUseDnnModel(false)
    state.append(try model.getUseDnnModel() ? 1 : 0)
    try expectNumbers(state, "checker/state")
  }

  @Test func invalidThresholdWindow() throws {
    let detector = try Detector.create()
    var params = try Parameters()
    params.adaptiveThreshWinSizeStep = 0
    #expect(throws: OpenCVError.self) { try detector.setDetectionParams(params) }
    params.adaptiveThreshWinSizeStep = 12
    params.adaptiveThreshWinSizeMax = params.adaptiveThreshWinSizeMin - 1
    #expect(throws: OpenCVError.self) { try detector.setDetectionParams(params) }
    try settings(detector.getDetectionParams(), "defaults")
  }
}
