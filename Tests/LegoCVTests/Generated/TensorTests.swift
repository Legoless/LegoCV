import LegoCV
import Testing

@Suite(.checksKeptArguments) struct TensorTests {
  @Test func ranksSlicesAndRepetition() throws {
    let a = try Mat(shape: [2, 3, 4], elements: (0..<24).map(Int32.init))
    try expect(CV.transpose(a, order: [1, 2, 0]), matches: "core/permuted")
    try expect(CV.flipND(a, axis: 1), matches: "core/flipND")
    let withOnes = try CV.unsqueeze(a, axes: [1, 4])
    try expect(withOnes, matches: "core/unsqueezed")
    try expect(CV.squeeze(withOnes, axes: [1]), matches: "core/squeezed")
    try expect(CV.flatten(a, startAxis: 1), matches: "core/flat")
    try expect(CV.reshape(a, newShape: [0, 2, -1]), matches: "core/reshaped")
    try expect(CV.slice(a, starts: [1, 0, 3], ends: [-1, 3, -1], steps: [-1, 2, -2]), matches: "core/strided")
    try expect(CV.repeat(a, repeats: [2, 1, 3]), matches: "core/tiledND")
    let parts = try CV.split(a, axis: 1, sizes: [1, 2])
    try #require(parts.count == 2)
    try expect(parts[0], matches: "core/firstPart")
    try expect(parts[1], matches: "core/lastPart")
    try expect(CV.concat([parts[1], parts[0]], axis: 1), matches: "core/lastFirst")
    #expect(throws: OpenCVError.self) { try CV.slice(a, starts: [1], ends: [2], steps: [0]) }
    #expect(throws: OpenCVError.self) { try CV.reshape(a, newShape: [-1, -1]) }
    #expect(throws: OpenCVError.self) { try CV.repeat(a, repeats: [1, -1, 2]) }
    #expect(throws: OpenCVError.self) { try CV.split(a, axis: 1, sizes: [1, 1]) }
  }

  @Test func reductionsTiesAndMultipleResults() throws {
    let a = try Mat(shape: [2, 3, 4], elements: (0..<24).map(Float.init))
    let params = try ReduceParams(rtype: .sum, axes: [0, -1], keepdims: false, dtype: .float64)
    try expect(CV.reduce(a, params: params), matches: "core/reducedND")
    let b = try Mat(rows: 3, cols: 4, elements: [Float(8), -2, 7, -2, 9, 3, 4, 5, 9, -1, 7, 2])
    try expect(CV.reduceArgMin(b, axis: 1, lastIndex: true), matches: "core/argMin")
    try expect(CV.reduceArgMax(b, axis: 0), matches: "core/argMax")
    let c = try Mat(rows: 3, cols: 4, elements: [Float(2), -1, 4, 1, 3, 8, 11, 0, -6, 2, 4, 8])
    let results = try CV.texpr("({0} - 2*{1}, {1} + {0}*{0})", inputs: [b, c])
    try #require(results.count == 2)
    try expect(results[0], matches: "core/linearExpression")
    try expect(results[1], matches: "core/quadraticExpression")
    #expect(throws: OpenCVError.self) { try CV.texpr("{1} - {0}", inputs: [b]) }
  }

  @Test func joiningPaddedColorImages() throws {
    let image = try fixture("input/scene")
    let patch = try image.region(rows: 3..<5, cols: 6..<11)
    let second = try image.region(rows: 7..<9, cols: 15..<20)
    try expect(CV.transpose(patch), matches: "core/transposed")
    try expect(CV.flip(patch, flipCode: 0), matches: "core/flipped")
    try expect(CV.repeat(patch, ny: 3, nx: 2), matches: "core/tiled")
    try expect(CV.hconcat([patch, second]), matches: "core/joinedCols")
    try expect(CV.vconcat([second, patch]), matches: "core/joinedRows")
    #expect(throws: OpenCVError.self) { try CV.hconcat([image, patch]) }
  }

  @Test func channelLayoutExpansionAndInference() throws {
    let shape = MatShape([2, 5, 3, 4], layout: .nchw)
    let blocked = try shape.toLayout(.block, C0: 4)
    let expanded = try #require(MatShape([1, 3, 1]).expand(MatShape([2, 1, 4])).sizes)
    let inferred = try #require(shape.reshape(MatShape([0, 3, -1])).sizes)
    let channels = try [shape.channels(), blocked.channels(), blocked.C]
    let scalar = try MatShape([]).isScalar() ? 1 : 0
    try expectNumbers((channels + expanded + inferred + [scalar]).map(Double.init), "math/shapes")
    #expect(throws: OpenCVError.self) { try shape.expand(MatShape([5, 2])) }
  }

  @Test func paddedShapeIsReadByRow() throws {
    let source = try Mat(rows: 1, cols: 3, elements: [Int16(2), 7, 5])
    let shape = try Mat(rows: 3, cols: 2, elements: [Int32(2), 7, 4, 9, 3, 5]).region(rows: 0..<3, cols: 0..<1)
    let expanded = try CV.broadcast(source, shape: shape)
    #expect(expanded.shape == [2, 4, 3])
    try expect(expanded, matches: "core/broadcast")
    try expect(CV.broadcast(source, shape: expanded.shape), matches: "core/broadcast")
  }

  @Test func missingChannelAxes() {
    let short = MatShape([5], layout: .nchw)
    #expect(throws: OpenCVError.self) { try short.channels() }
    #expect(throws: OpenCVError.self) { try short.toLayout(.nhwc) }
    #expect(throws: OpenCVError.self) { try MatShape([3, 5], layout: .block, C: 7).toLayout(.nchw) }
  }
}

// Test both deprecated signatures without turning off deprecation warnings for the suite.
protocol LegacyCoreCalls {
  static func getThreadNum() throws(OpenCVError) -> Int
  static func transposeND(_ src: Mat, order: [Int]) throws(OpenCVError) -> Mat
}
extension CV: LegacyCoreCalls {}

extension TensorTests {
  @Test func legacyTranspose() throws {
    let input = try Mat(shape: [2, 3, 4], elements: (0..<24).map(Int32.init))
    let legacy: any LegacyCoreCalls.Type = CV.self
    try expect(legacy.transposeND(input, order: [1, 2, 0]), matches: "core/permuted")
  }
}
