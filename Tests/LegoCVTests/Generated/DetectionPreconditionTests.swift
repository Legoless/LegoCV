import Testing
@testable import LegoCV

extension PreconditionTests {
  @Test func siftAcceptsKeypointsFromDetectorsWithoutOrientation() throws {
    let image = try fixture("input/corners")
    let sift = try SIFT.create()
    let supplied = try [KeyPoint(x: 70, y: 70, size: 12), KeyPoint(x: 90, y: 80, size: 10, angle: 450)]
    var single = supplied
    let descriptors = try sift.compute(image, keypoints: &single)
    #expect(single.map(\.angle) == [359, 90])
    // Rounding near an integer descriptor bin can differ by one on vectorized backends.
    try expect(descriptors, matches: "Generated/siftAngles", .rounding)
    var batch = [supplied, supplied]
    let multiple = try sift.compute([image, image], keypoints: &batch)
    #expect(batch == [single, single])
    try #require(multiple.count == 2)
    for matrix in multiple { try expect(matrix, matches: "Generated/siftAngles", .rounding) }
    var provided = supplied
    let combined = try sift.detectAndCompute(image, keypoints: &provided)
    #expect(provided == single)
    try expect(combined, matches: "Generated/siftAngles", .rounding)
    var invalid = try [KeyPoint(x: 70, y: 70, size: 12, angle: .nan)]
    rejected { _ = try sift.compute(image, keypoints: &invalid) }
    var other = supplied
    _ = try ORB.create().compute(image, keypoints: &other)
    #expect(other.map(\.angle) == [-1, 450])
  }

  @Test func alignmentRequiresFiveLandmarks() throws {
    let data = try fixture("Generated/network").elements(as: UInt8.self)
    let recognizer = try FaceRecognizerSF.create("onnx", bufferModel: data, bufferConfig: [])
    let image = try fixture("input/scene")
    for box in [Mat(), try Mat(rows: 1, cols: 4, depth: .float32), try Mat(rows: 1, cols: 14, depth: .float64)] {
      rejected { _ = try recognizer.alignCrop(image, faceBox: box) }
    }
    let box = try Mat(rows: 1, cols: 14, elements: [Float(10), 10, 50, 50, 20, 20, 40, 20, 30, 30, 22, 40, 38, 40])
    let face = try recognizer.alignCrop(image, faceBox: box)
    #expect(face.shape == [112, 112] && face.channels == 3)
  }

  @Test func dictionaryDistancesRequireOneValuePerMarkerCell() throws {
    let dictionary = try CV.aruco.getPredefinedDictionary(.dict4x4_50)
    for side in [3, 6] {
      rejected { _ = try dictionary.getDistanceToId(ones(side, side), id: 49) }
      let ratios = try Mat(rows: side, cols: side, depth: .float32)
      rejected { _ = try dictionary.getDistanceToId(ratios, id: 49, allRotations: true, validBitIdThreshold: 0.5) }
    }
    let ratios = try dictionary.getMarkerBits(49)
    let bits = try Mat(rows: 4, cols: 4, elements: ratios.elements(as: Float.self).map { UInt8($0) })
    let distance = try dictionary.getDistanceToId(bits, id: 49)
    let weighted = try dictionary.getDistanceToId(ratios, id: 49, allRotations: true, validBitIdThreshold: 0.5)
    try expectNumbers([Double(distance), Double(weighted)], "markerCellDistances")
  }
}
