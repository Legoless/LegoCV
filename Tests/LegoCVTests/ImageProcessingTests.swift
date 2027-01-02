import Testing
@testable import LegoCV

/// Results compared with C++. See Tests/ReferenceFixtures for the calls.
@Suite(.checksKeptArguments) struct ReferenceTests {
  @Test func cvtColor() throws {
    let scene = try fixture("input/scene")
    // Rounding: the weighted sum uses other fixed-point factors on some CPUs.
    try expect(scene.converted(.bgr2gray), matches: "imgproc/cvtColor-bgr2gray", .rounding)
    try expect(fixture("imgproc/cvtColor-bgr2gray").converted(.gray2bgr), matches: "imgproc/cvtColor-gray2bgr")
    try expect(scene.converted(.bgr2rgb), matches: "imgproc/cvtColor-bgr2rgb")
  }

  @Test func resize() throws {
    let scene = try fixture("input/scene")
    try expect(scene.resized(to: size(33, 25), interpolation: .nearest), matches: "imgproc/resize-nearest")
    // Rounding: the vector code for each CPU uses its own fixed-point or float arithmetic.
    try expect(scene.resized(to: size(33, 25)), matches: "imgproc/resize-linear", .rounding)
    try expect(scene.resized(to: size(101, 70), interpolation: .cubic), matches: "imgproc/resize-cubic", .rounding)
    try expect(scene.resized(to: size(33, 25), interpolation: .area), matches: "imgproc/resize-area", .rounding)
  }

  @Test func gaussianBlur() throws {
    let scene = try fixture("input/scene")
    // Rounding: KleidiCV and Carotene on ARM round differently from OpenCV's own code.
    try expect(scene.gaussianBlurred(kernel: size(5, 5), sigmaX: 1.2), matches: "imgproc/GaussianBlur-5x5", .rounding)
    try expect(
      scene.gaussianBlurred(kernel: size(7, 3), sigmaX: 1.5, sigmaY: 0.8), matches: "imgproc/GaussianBlur-7x3", .rounding)
  }

  /// Equal values give equal results: the pixels around a region have no influence.
  @Test func gaussianBlurOfARegion() throws {
    let region = try fixture("input/scene").region(rows: 8..<38, cols: 10..<50)
    let blurred = try region.gaussianBlurred(kernel: size(5, 5), sigmaX: 1.2)
    try expect(blurred, matches: "imgproc/GaussianBlur-region", .rounding)
    let blurredCopy = try region.copy().gaussianBlurred(kernel: size(5, 5), sigmaX: 1.2)
    #expect(try blurred.elements() == blurredCopy.elements(as: UInt8.self))
  }

  @Test func canny() throws {
    // The input is the reference, so a difference in cvtColor has no influence. Canny uses only integers.
    let gray = try fixture("imgproc/cvtColor-bgr2gray")
    try expect(gray.canny(low: 50, high: 150), matches: "imgproc/Canny")
    try expect(gray.canny(low: 400, high: 900, aperture: 5, l2Gradient: true), matches: "imgproc/Canny-5-l2")
  }

  @Test func orb() throws {
    let (points, descriptors) = try ORB.create(nfeatures: 60)
      .detectAndCompute(fixture("input/corners"), mask: Mat())
    let reference = try fixture("features/ORB-keypoints")
    #expect(reference.rows > 40)
    try #require(points.count == reference.rows)
    try #require(descriptors.shape == [points.count, 32])

    // OpenCV finds the same points in another order on Linux. Sort them as the fixture does, and
    // each descriptor with its point.
    let order = points.indices.sorted { a, b in
      let (p, q) = (points[a], points[b])
      return (p.octave, p.pt.y, p.pt.x) < (q.octave, q.pt.y, q.pt.x)
    }
    let table = order.map { points[$0] }.flatMap {
      [$0.pt.x, $0.pt.y, $0.size, $0.angle, $0.response, Float($0.octave), Float($0.classId)]
    }
    let rows = try descriptors.elements(as: UInt8.self)
    let sortedDescriptors = order.flatMap { rows[($0 * 32)..<($0 * 32 + 32)] }

    // Angles and responses are 32-bit floats, and the compiler may fuse their multiplications and
    // additions.
    for (actual, expected) in zip(table, try reference.elements(as: Float.self)) {
      #expect(abs(actual - expected) <= 1e-4 * max(1, abs(expected)))
    }
    // 1 %: a slightly different angle or blur can flip a comparison between two pixels.
    let expected = try fixture("features/ORB-descriptors")
    try #require(descriptors.shape == expected.shape)
    let bits = zip(sortedDescriptors, try expected.elements(as: UInt8.self))
      .reduce(0) { $0 + ($1.0 ^ $1.1).nonzeroBitCount }
    #expect(Double(bits) <= 0.01 * Double(expected.elementCount * 8))
  }
}

@Suite(.checksKeptArguments) struct OperationTests {
  @Test func orbWithoutFeatures() throws {
    let (points, descriptors) = try ORB.create().detectAndCompute(Mat(rows: 100, cols: 100), mask: Mat())
    #expect(points.isEmpty && descriptors.isEmpty)
  }

  @Test func argumentsThatDoNotFit() throws {
    let m = try counting(rows: 8, cols: 8)
    expectError(code: Code.outOfRange, containing: "32-bit") { _ = try m.resized(to: size(.max, 1)) }
    expectError(code: Code.outOfRange, containing: "32-bit") {
      _ = try m.gaussianBlurred(kernel: size(.min, 1), sigmaX: 1)
    }
    expectError(code: Code.outOfRange, containing: "32-bit") { _ = try m.canny(low: 1, high: 2, aperture: 1 << 32) }
    expectError(code: Code.outOfRange, containing: "32-bit") { _ = try ORB.create(nfeatures: 1 << 40) }
    #expect(throws: OpenCVError.self) { try m.resized(to: size(-1, 5)) }
    #expect(throws: OpenCVError.self) { try m.canny(low: 1, high: 2, aperture: 4) }
    #expect(throws: OpenCVError.self) { try m.converted(.bgr2gray) }
  }

  @Test func destinationIsReused() throws {
    let source = try fixture("input/scene")
    var destination = try source.converted(.bgr2gray)
    let before = address(destination)
    try source.convert(.bgr2gray, into: &destination)
    #expect(address(destination) == before)
    try expect(destination, matches: "imgproc/cvtColor-bgr2gray", .rounding)

    // A shape or type that doesn't fit gets new memory.
    try source.convert(.bgr2rgb, into: &destination)
    #expect(destination.channels == 3)
    try expect(destination, matches: "imgproc/cvtColor-bgr2rgb")
  }

  @Test func everyOperationReusesItsDestination() throws {
    let gray = try fixture("imgproc/cvtColor-bgr2gray")
    func check(_ operation: (inout Mat) throws -> Void) throws {
      var destination = Mat()
      try operation(&destination)
      let (first, values) = (address(destination), try destination.elements(as: UInt8.self))
      try operation(&destination)
      #expect(address(destination) == first)
      #expect(try destination.elements() == values)
    }
    try check { try gray.convert(.gray2bgr, into: &$0) }
    try check { try gray.resize(to: size(20, 30), into: &$0) }
    try check { try gray.gaussianBlur(kernel: size(3, 3), sigmaX: 1, into: &$0) }
    try check { try gray.canny(low: 50, high: 150, into: &$0) }
  }

  @Test func sharedDestinationIsNotOverwritten() throws {
    let source = try Mat(rows: 8, cols: 8, channels: 3)
    var destination = try counting(rows: 8, cols: 8)
    let copy = destination
    try source.convert(.bgr2gray, into: &destination)
    #expect(try copy.elements() == (0..<64).map { UInt8($0) })
    #expect(try destination.elements() == [UInt8](repeating: 0, count: 64))

    // A region has the right size too, and its pixels belong to a larger image.
    let whole = try counting(rows: 10, cols: 10)
    var region = try whole.region(rows: 1..<9, cols: 1..<9)
    try source.convert(.bgr2gray, into: &region)
    #expect(try whole.elements() == (0..<100).map { UInt8($0) })
    #expect(try region.elements() == [UInt8](repeating: 0, count: 64))
  }

  @Test func destinationCanBeTheSource() throws {
    let gray = try fixture("imgproc/cvtColor-bgr2gray")
    let expected = try gray.gaussianBlurred(kernel: size(5, 5), sigmaX: 1.2).elements(as: UInt8.self)

    var image = try gray.copy()
    try image.gaussianBlur(kernel: size(5, 5), sigmaX: 1.2, into: &image)
    #expect(try image.elements() == expected)

    // Same value under another name, and a region of the destination.
    image = try gray.copy()
    let same = image
    try same.gaussianBlur(kernel: size(5, 5), sigmaX: 1.2, into: &image)
    #expect(try image.elements() == expected)
    #expect(try same.elements() == gray.elements(as: UInt8.self))

    image = try gray.copy()
    try image.region(rows: 0..<64, cols: 0..<80).gaussianBlur(kernel: size(5, 5), sigmaX: 1.2, into: &image)
    #expect(try image.elements() == expected)
  }

  @Test func failedOperationLeavesAValidDestination() throws {
    var destination = try counting(rows: 4, cols: 4)
    #expect(throws: OpenCVError.self) { try Mat().convert(.bgr2gray, into: &destination) }
    try fixture("input/scene").convert(.bgr2rgb, into: &destination)
    try expect(destination, matches: "imgproc/cvtColor-bgr2rgb")
  }

  @Test func aFailedAllocationLeavesAValidDestination() throws {
    let source = try counting(rows: 4, cols: 4)
    var destination = try counting(rows: 2, cols: 2)
    expectAllocationFailure {
      try source.gaussianBlur(kernel: size(3, 3), sigmaX: 1, into: &destination)
    }
    // A nonempty shape without pixels would make OpenCV read a null pointer on copy.
    try #require(destination.shape == [])
    #expect(try destination.copy().isEmpty)
    try source.gaussianBlur(kernel: size(3, 3), sigmaX: 1, into: &destination)
    #expect(destination.shape == source.shape)
  }

  @Test func aFailedAllocationLeavesASharedDestinationUnchanged() throws {
    let source = try counting(rows: 4, cols: 4)
    let original = try counting(rows: 2, cols: 2)
    var destination = original
    expectAllocationFailure { try source.resize(to: size(8, 8), into: &destination) }
    #expect(destination.shape == [2, 2] && address(destination) == address(original))
    #expect(try destination.copy().elements() == [0, 1, 2, 3] as [UInt8])
  }
}

/// OpenCV can keep the shape of an existing destination, for example [8] instead of [1, 8].
@Suite(.checksKeptArguments) struct DestinationTests {
  typealias Operation = (
    name: String, new: @Sendable (Mat) throws -> Mat, into: @Sendable (Mat, inout Mat) throws -> Void
  )

  static let operations: [Operation] = [
    ("cvtColor", { try $0.converted(.bgr2gray) }, { try $0.convert(.bgr2gray, into: &$1) }),
    ("resize", { try $0.resized(to: size(8, 1)) }, { try $0.resize(to: size(8, 1), into: &$1) }),
    (
      "GaussianBlur", { try $0.gaussianBlurred(kernel: size(3, 3), sigmaX: 1) },
      { try $0.gaussianBlur(kernel: size(3, 3), sigmaX: 1, into: &$1) }
    ),
    ("Canny", { try $0.canny(low: 5, high: 10) }, { try $0.canny(low: 5, high: 10, into: &$1) }),
  ]

  // Make each destination in the loop. Keeping it in an array would force a copy on write
  // and hide any differences caused by reuse.
  static let destinations: [(String, @Sendable () throws -> Mat)] = [
    ("empty", { Mat() }),
    ("scalar", { try Mat(shape: []) }),
    ("scalar BGR", { try Mat(shape: [], channels: 3) }),
    ("vector", { try Mat(shape: [8]) }),
    ("vector BGR", { try Mat(shape: [8], channels: 3) }),
    ("column", { try Mat(rows: 8, cols: 1) }),
    ("row", { try Mat(rows: 1, cols: 8) }),
    ("rectangle", { try Mat(rows: 2, cols: 4) }),
    ("cube", { try Mat(shape: [2, 2, 2]) }),
    ("row BGR", { try Mat(rows: 1, cols: 8, channels: 3) }),
    ("column BGR", { try Mat(rows: 8, cols: 1, channels: 3) }),
    ("region", { try counting(rows: 4, cols: 8).region(rows: 1..<3, cols: 2..<6) }),
    ("float", { try Mat(rows: 1, cols: 2, depth: .float32) }),
  ]

  @Test(arguments: [(1, 1), (1, 8), (8, 1), (2, 4)])
  func sameResultAsANewMatrix(rows: Int, cols: Int) throws {
    let source = try counting(rows: rows, cols: cols, channels: 3)
    for operation in Self.operations {
      let expected = try operation.new(source)
      for (name, make) in Self.destinations {
        var destination = try make()
        try operation.into(source, &destination)
        let label = "\(operation.name) of \(rows) x \(cols) into \(name)"
        #expect(destination.shape == expected.shape, "\(label): \(destination.shape)")
        #expect(destination.depth == expected.depth && destination.channels == expected.channels, "\(label)")
        #expect(try destination.elements(as: UInt8.self) == expected.elements(as: UInt8.self), "\(label)")
      }
    }
  }

  @Test func aVectorIsReplacedAndTheImageIsReused() throws {
    let source = try counting(rows: 1, cols: 8, channels: 3)
    var destination = try Mat(shape: [8])
    #expect(try allocations { try source.convert(.bgr2gray, into: &destination) } > 0)
    #expect(destination.shape == [1, 8])
    let before = address(destination)
    try source.convert(.bgr2gray, into: &destination)
    #expect(destination.shape == [1, 8] && address(destination) == before)
  }
}
