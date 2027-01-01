import Testing
@testable import LegoCV

/// Compiled by test-all.sh in the temporary package with all modules.
@Suite struct OtherModules {
  @Test func orbFactoryAndBaseMethod() throws {
    let source = try fixture("input/corners")
    let detector: Feature2D = try ORB.create(nfeatures: 60)
    let (keys, descriptors) = try detector.detectAndCompute(source, mask: Mat())
    let expected = try fixture("features/ORB-keypoints")
    try #require(keys.count == expected.rows)
    try #require(descriptors.shape == [keys.count, 32])
    // Keep each descriptor with its keypoint when the backend returns a different order.
    let order = keys.indices.sorted {
      let (a, b) = (keys[$0], keys[$1])
      return (a.octave, a.pt.y, a.pt.x) < (b.octave, b.pt.y, b.pt.x)
    }
    let table = order.map { keys[$0] }.flatMap {
      [$0.pt.x, $0.pt.y, $0.size, $0.angle, $0.response, Float($0.octave), Float($0.class_id)]
    }
    // Same rounding allowances as the hand-written wrapper. Float multiply-add can be fused,
    // and a small change of angle can flip a few descriptor bits.
    for (a, b) in zip(table, try expected.elements(as: Float.self)) {
      #expect(abs(a - b) <= 1e-4 * max(1, abs(b)))
    }
    let reference = try fixture("features/ORB-descriptors")
    try #require(descriptors.shape == reference.shape)
    let rows = try descriptors.elements(as: UInt8.self)
    let sorted = order.flatMap { rows[($0 * 32)..<($0 * 32 + 32)] }
    let bits = zip(sorted, try reference.elements(as: UInt8.self))
      .reduce(0) { $0 + ($1.0 ^ $1.1).nonzeroBitCount }
    #expect(Double(bits) <= 0.01 * Double(reference.elementCount * 8))
  }

  @Test func propertyHandlesAreIndependent() throws {
    let filter = try KalmanFilter(dynamParams: 2, measureParams: 1)
    var input = try Mat(rows: 2, cols: 1, elements: [Float(1), 2])
    try filter.setStatePre(input)
    let snapshot = try filter.getStatePre()
    try CV.setIdentity(&input)
    #expect(try filter.getStatePre().elements(as: Float.self) == [1, 2])
    try filter.setStatePre(input)
    #expect(try snapshot.elements(as: Float.self) == [1, 2])
    #expect(try filter.getStatePre().elements(as: Float.self) == [1, 0])
  }
}
