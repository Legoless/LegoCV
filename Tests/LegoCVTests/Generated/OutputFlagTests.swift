import LegoCV
import Testing

@Suite(.checksKeptArguments) struct OutputFlagTests {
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
