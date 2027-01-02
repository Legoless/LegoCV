import LegoCV
import Testing

@Suite(.checksKeptArguments) struct OutputFlagTests {
  @Test func integerThresholdLimitsPreserveUnselectedPixels() throws {
    let mask = try Mat(rows: 2, cols: 3, elements: [UInt8(0), 1, 0, 3, 1, 0])
    let bits = try Mat(rows: 2, cols: 3, elements: [false, true, false, true, true, false])
    var results = [Double]()
    func check<T: FixedWidthInteger & MatElement>(_ type: T.Type) throws {
      let low = Double(T.min), high = Double(T.max)
      for channels in [1, 3] {
        let pixels = (0..<(6 * channels)).map { T(10 + 6 * $0) }
        let src = try Mat(rows: 2, cols: 3, channels: channels, elements: pixels)
        let original = try Mat(rows: 2, cols: 3, channels: channels, elements: [T](repeating: 44, count: pixels.count))
        for mode: ThresholdTypes in [.binary, .binaryInv, .trunc, .tozero, .tozeroInv] {
          for level in [low - 0.25, low, 43.75, high - 0.25, high, high + 1] {
            var dst = original
            results.append(try CV.thresholdWithMask(src, dst: &dst, mask: channels == 1 ? mask : bits,
                                                    thresh: level, maxval: 202, type: mode))
            #expect(dst.shape == src.shape && dst.channels == channels)
            results += try dst.elements(as: T.self).map(Double.init)
          }
        }
      }
    }
    try check(UInt8.self)
    try check(UInt16.self)
    try check(Int16.self)
    try expectNumbers(results, "flags/thresholdLimits")
  }

  @Test func dryRunKeepsSharedAndNestedDestinationsStrided() throws {
    let source = try Mat(rows: 2, cols: 5, elements: [UInt8(2), 7, 51, 22, 65, 12, 99, 73, 8, 95])
    let mask = try Mat(rows: 2, cols: 5, elements: [UInt8(0), 3, 0, 1, 0, 1, 0, 1, 2, 0])
    let backing = try Mat(rows: 4, cols: 9, elements: (0..<36).map(UInt8.init))
    let original = try backing.region(rows: 1..<3, cols: 2..<7)
    var plain = original, masked = original, nested = original
    let dry: ThresholdTypes = [.otsu, .dryrun]
    let level = try CV.threshold(source, thresh: 0, maxval: 143, type: dry, into: &plain)
    let partial = try CV.thresholdWithMask(source, dst: &masked, mask: mask, thresh: 0, maxval: 171, type: dry)
    let indirect = try nested.withMutableRegion(rows: 0..<2, cols: 0..<5) { part in
      try CV.threshold(source, thresh: 0, maxval: 143, type: dry, into: &part)
    }
    let expected = try fixture("Generated/flags/threshold").elements(as: Double.self)
    #expect([level, partial, indirect] == [expected[0], expected[4], expected[0]])
    for dst in [plain, masked, nested] {
      #expect(dst.byteStrides == original.byteStrides)
      #expect(try dst.elements(as: UInt8.self) == original.elements(as: UInt8.self))
    }
  }

  @Test func dryRunAndMaskedThresholds() throws {
    let source = try Mat(rows: 2, cols: 5, elements: [UInt8(2), 7, 51, 22, 65, 12, 99, 73, 8, 95])
    let mask = try Mat(rows: 2, cols: 5, elements: [UInt8(0), 3, 0, 1, 0, 1, 0, 1, 2, 0])
    let before = try Mat(rows: 2, cols: 5, elements: [UInt8](repeating: 31, count: 10))
    let dry: ThresholdTypes = [.binary, .otsu, .dryrun]
    var dst = before
    let level = try CV.threshold(source, thresh: 0, maxval: 143, type: dry, into: &dst)
    try expect(dst, matches: "imgproc/dryRun")
    let fresh = try CV.threshold(source, thresh: 0, maxval: 143, type: dry)
    var other = try Mat(rows: 1, cols: 3, elements: [Int16(11), -9, 5])
    _ = try CV.threshold(source, thresh: 0, maxval: 143, type: dry, into: &other)
    try expect(other, matches: "imgproc/dryRunOtherSize")
    dst = before
    let partial = try CV.thresholdWithMask(source, dst: &dst, mask: mask, thresh: 29, maxval: 151, type: .binaryInv)
    try expect(dst, matches: "imgproc/thresholdMasked")
    let maskedDry = try CV.thresholdWithMask(source, dst: &dst, mask: mask, thresh: 0, maxval: 171, type: dry)
    try expect(dst, matches: "imgproc/thresholdMaskedDry")
    try expect(before, matches: "imgproc/dryRun")
    try expectNumbers([level, fresh.result, fresh.dst.isEmpty ? 1 : 0, partial, maskedDry], "flags/threshold")
    let bits = try Mat(rows: 2, cols: 5, elements: mask.elements(as: UInt8.self).map { $0 != 0 })
    dst = before
    _ = try CV.thresholdWithMask(source, dst: &dst, mask: bits, thresh: 29, maxval: 151, type: .binaryInv)
    try expect(dst, matches: "imgproc/thresholdMasked")
    for invalid in [try Mat(rows: 2, cols: 5, depth: .float32), try Mat(rows: 2, cols: 5, channels: 2)] {
      #expect(throws: OpenCVError.self) {
        try CV.thresholdWithMask(source, dst: &dst, mask: invalid, thresh: 29, maxval: 151, type: .binary)
      }
    }
  }

  @Test func multipleAttemptsImproveASeededClusterSplit() throws {
    let samples = try Mat(rows: 4, cols: 2, elements: [Float(1), -2, 17, -2, 1, 2, 17, 2])
    let horizontal = try Mat(rows: 4, cols: 1, elements: [Int32(0), 0, 1, 1])
    let stop = TermCriteria(type: .count, maxCount: 8, epsilon: 0)
    let flags: KmeansFlags = [.useInitialLabels, .ppCenters]
    try CV.setRNGSeed(617)
    var labels = horizontal
    let initial = try CV.kmeans(samples, K: 2, bestLabels: &labels, criteria: stop, attempts: 1, flags: flags)
    labels = horizontal
    let best = try CV.kmeans(samples, K: 2, bestLabels: &labels, criteria: stop, attempts: 4, flags: flags)
    #expect(best.result < initial.result)
    try expectNumbers([initial.result, best.result], "flags/attempts")
    try expect(labels, matches: "core/restartedLabels")
    try expect(best.centers, matches: "core/restartedCenters")
  }

  @Test func suppliedClusterLabelsAndCovarianceMean() throws {
    let samples = try Mat(rows: 5, cols: 2, elements: [Float(9), 7, -3, 1, 8, 11, -1, 2, -2, 4])
    var labels = try Mat(rows: 5, cols: 1, elements: [Int32(0), 1, 0, 1, 1])
    let criteria = TermCriteria(type: .count, maxCount: 8, epsilon: 0)
    let fit = try CV.kmeans(samples, K: 2, bestLabels: &labels, criteria: criteria, attempts: 1, flags: .useInitialLabels)
    try expect(labels, matches: "core/seededLabels")
    try expect(fit.centers, matches: "core/seededCenters")
    let row = try samples.reshaped(to: [1, 5], channels: 2)
    var rowLabels = try Mat(rows: 1, cols: 5, elements: [Int32(1), 0, 1, 0, 0])
    let reversed = try CV.kmeans(row, K: 2, bestLabels: &rowLabels, criteria: criteria, attempts: 1, flags: .useInitialLabels)
    try expect(rowLabels, matches: "core/seededRowLabels")
    try expect(reversed.centers, matches: "core/seededRowCenters")
    // Compactness sums squared Float distances. Fused multiply-add can change their last bit.
    try expectNumbers([fit.result, reversed.result], "flags/compactness", tolerance: 2e-6)
    var mean = try Mat(rows: 1, cols: 2, elements: [Float(1.5), -2])
    let original = mean
    try expect(CV.calcCovarMatrix(samples, mean: &mean, flags: [.rows, .normal, .useAvg]),
               matches: "core/seededCovariance")
    try expect(mean, matches: "core/seededMean")
    #expect(try original.elements(as: Float.self) == [1.5, -2])
    #expect(throws: OpenCVError.self) {
      var missing = Mat()
      return try CV.calcCovarMatrix(samples, mean: &missing, flags: [.rows, .normal, .useAvg])
    }
  }

  @Test func invalidInitialLabelsAreRejectedBeforeAllocation() throws {
    let samples = try Mat(rows: 5, cols: 2, elements: [Float(9), 7, -3, 1, 8, 11, -1, 2, -2, 4])
    let criteria = TermCriteria(type: .count, maxCount: 8, epsilon: 0)
    for initial in [Mat(), try Mat(rows: 4, cols: 1, depth: .int32), try Mat(rows: 5, cols: 1, depth: .float32)] {
      var labels = initial
      #expect(throws: OpenCVError.self) {
        try CV.kmeans(samples, K: 2, bestLabels: &labels, criteria: criteria, attempts: 1, flags: .useInitialLabels)
      }
      #expect(labels.shape == initial.shape && labels.depth == initial.depth)
    }
  }
}
