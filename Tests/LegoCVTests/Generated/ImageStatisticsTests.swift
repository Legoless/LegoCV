import LegoCV
import Testing

@Suite(.checksKeptArguments) struct ImageStatisticsTests {
  private func patches() throws -> (Mat, Mat) {
    let source = try fixture("input/scene")
    return try (source.region(rows: 9..<18, cols: 12..<25), source.region(rows: 23..<32, cols: 35..<48))
  }

  @Test func integralOutputsInOrder() throws {
    let (a, _) = try patches()
    try expect(CV.integral(a), matches: "imgproc/integral")
    let pair = try CV.integral2(a, sdepth: .int32, sqdepth: .float64)
    try expect(pair.sum, matches: "imgproc/integral")
    try expect(pair.sqsum, matches: "imgproc/squares")
    let all = try CV.integral3(a)
    try expect(all.sum, matches: "imgproc/integral")
    try expect(all.sqsum, matches: "imgproc/squares")
    try expect(all.tilted, matches: "imgproc/tilted")
    var (sum, squares, tilted) = (a, a, a)
    try CV.integral3(a, sdepth: .int32, sqdepth: .float64, into: &sum, sqsum: &squares, tilted: &tilted)
    try expect(sum, matches: "imgproc/integral")
    try expect(squares, matches: "imgproc/squares")
    try expect(tilted, matches: "imgproc/tilted")
  }

  @Test func maskedAccumulatorsKeepTheOtherPixels() throws {
    let (a, b) = try patches()
    let original = try fixture("imgproc/initialSum"), mask = try fixture("imgproc/pixelMask")
    var dst = original
    try CV.accumulate(a, dst: &dst, mask: mask)
    try expect(dst, matches: "imgproc/accumulated")
    try CV.accumulateSquare(b, dst: &dst, mask: mask)
    try expect(dst, matches: "imgproc/accumulatedSquares")
    try CV.accumulateProduct(a, b, dst: &dst, mask: mask)
    try expect(dst, matches: "imgproc/accumulatedProducts")
    try CV.accumulateWeighted(a, dst: &dst, alpha: 0.375, mask: mask)
    try expect(dst, matches: "imgproc/accumulatedWeights")
    try CV.accumulateWeighted(b, dst: &dst, alpha: 0.5)
    try expect(dst, matches: "imgproc/accumulatedAll")
    try expect(original, matches: "imgproc/initialSum")
    #expect(throws: OpenCVError.self) { try CV.accumulate(a, dst: &dst, mask: b) }
  }

  @Test func jointHistogramAccumulationAndBackProjection() throws {
    let (source, _) = try patches()
    let patch = try fixture("input/scene").region(rows: 21..<30, cols: 47..<60)
    let images = try [source, CV.extractChannel(patch, coi: 1)]
    let bins = [5, 3], channels = [0, 3], ranges: [Float] = [0, 128, 72, 132]
    let mask = try fixture("imgproc/pixelMask")
    var hist = try CV.calcHist(images, channels: channels, mask: mask, histSize: bins, ranges: ranges)
    let original = hist
    let other = try CV.calcHist(images, channels: channels, mask: Mat(), histSize: bins, ranges: ranges)
    try expect(other, matches: "imgproc/jointAll")
    // Chi-squared distance sums Double quotients in a CPU-dependent order.
    try expectNumbers([CV.compareHist(hist, other, method: .chisqr), CV.compareHist(hist, other, method: .intersect)],
                      "filters/histogram", tolerance: 1e-12)
    try CV.calcHist(images, channels: channels, mask: Mat(), histSize: bins, ranges: ranges, accumulate: true, into: &hist)
    try expect(hist, matches: "imgproc/jointAdded")
    try expect(original, matches: "imgproc/joint")
    try expect(CV.calcBackProject(images, channels: channels, hist: hist, ranges: ranges, scale: 1.5),
               matches: "imgproc/jointBack")
    #expect(throws: OpenCVError.self) {
      try CV.calcHist(images, channels: channels, mask: mask, histSize: bins, ranges: [0, 256])
    }
    #expect(throws: OpenCVError.self) {
      try CV.calcBackProject(images, channels: channels, hist: hist, ranges: [0, 128], scale: 1)
    }
  }

  @Test func windowedAndIterativeCorrelation() throws {
    let first = try fixture("imgproc/phaseSource"), second = try fixture("imgproc/phaseMoved")
    let window = try CV.createHanningWindow(size(48, 32), type: .float64)
    // Window coefficients use cos and sqrt, with rounding in the last bits of Double.
    try expect(window, matches: "imgproc/hanning", Tolerance(maximum: 1e-14, share: 1))
    let estimate = try CV.phaseCorrelate(first, second, window: window)
    let refined = try CV.phaseCorrelateIterative(first, second, l2size: 5, maxIters: 8)
    // Repeated Fourier transforms amplify rounding in the phase and the subpixel centroid.
    try expectNumbers([estimate.result.x, estimate.result.y, estimate.response, refined.x, refined.y],
                      "filters/correlation", tolerance: 1e-8)
    try expect(first, matches: "imgproc/phaseSource")
    try expect(second, matches: "imgproc/phaseMoved")
    #expect(throws: OpenCVError.self) { try CV.phaseCorrelateIterative(first, window.region(rows: 2..<5, cols: 0..<4)) }
  }

  @Test func blendingColorTablesAndTwoPlaneYUV() throws {
    let (a, b) = try patches()
    let left = try fixture("imgproc/leftWeights"), right = try fixture("imgproc/rightWeights")
    // The blend normalizes by a Float sum plus epsilon, then rounds to the nearest byte.
    try expect(CV.blendLinear(a, b, weights1: left, weights2: right), matches: "imgproc/blended", .rounding)
    let criteria = TermCriteria(type: [.count, .eps], maxCount: 3, epsilon: 0.75)
    try expect(CV.pyrMeanShiftFiltering(a, sp: 2.5, sr: 21.75, maxLevel: 1, termcrit: criteria), matches: "imgproc/meanShift")
    try expect(CV.applyColorMap(a, userColor: fixture("imgproc/palette")), matches: "imgproc/colored")
    let y = try fixture("imgproc/luma"), uv = try fixture("imgproc/chroma")
    try expect(CV.cvtColorTwoPlane(y, uv, code: .yuv2bgrNv12), matches: "imgproc/nv12")
    #expect(throws: OpenCVError.self) { try CV.cvtColorTwoPlane(y, uv, code: .bgr2gray) }
    #expect(throws: OpenCVError.self) { try CV.applyColorMap(a, userColor: b) }
  }
}
