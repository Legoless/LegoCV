import Testing
@testable import LegoCV

extension PreconditionTests {
  private func tracking(_ name: String) throws -> Mat { try fixture("Generated/ptcloud/\(name)") }

  private func settings(iterations: [Int] = [5, 3], gradients: [Float] = [5, 8]) throws -> OdometrySettings {
    let settings = try OdometrySettings()
    try settings.setCameraMatrix(tracking("trackingK"))
    try settings.setIterCounts(iterations)
    try settings.setMinGradientMagnitudes(gradients)
    try settings.setNormalWinSize(3)
    try settings.setNormalMethod(.crossProduct)
    return settings
  }

  @Test(arguments: [OdometryAlgoType.common, .fast])
  func odometryComparesFramesOfOneSize(_ algorithm: OdometryAlgoType) throws {
    let depth = try tracking("trackingDepth"), image = try tracking("trackingImage")
    let (rows, cols) = (0..<depth.rows, 0..<depth.cols)
    let flat = try depth.region(rows: 0..<(depth.rows - 2), cols: cols)
    let narrow = try depth.region(rows: rows, cols: 0..<(depth.cols - 2))
    let flatImage = try image.region(rows: 0..<(depth.rows - 2), cols: cols)
    let narrowImage = try image.region(rows: rows, cols: 0..<(depth.cols - 2))
    let icp = try Odometry(otype: .depth, settings: settings(), algtype: algorithm)
    let both = try Odometry(otype: .rgbDepth, settings: settings(), algtype: algorithm)
    for (small, smallImage) in [(flat, flatImage), (narrow, narrowImage)] {
      rejected { _ = try icp.compute(small, dstDepth: depth) }
      rejected { _ = try icp.compute(depth, dstDepth: small) }
      rejected { _ = try both.compute(small, srcRGB: smallImage, dstDepth: depth, dstRGB: image) }
      rejected { _ = try both.compute(depth, srcRGB: image, dstDepth: small, dstRGB: smallImage) }
      let first = try OdometryFrame(depth: small, image: smallImage), second = try OdometryFrame(depth: depth, image: image)
      // Preparing two frames together works for any pair of sizes.
      try both.prepareFrames(first, dstFrame: second)
      for odometry in [icp, both] { rejected { _ = try odometry.compute(first, dstFrame: second) } }
    }
    #expect(try icp.compute(flat, dstDepth: flat).rt.shape == [4, 4])
    #expect(try both.compute(narrow, srcRGB: narrowImage, dstDepth: narrow, dstRGB: narrowImage).rt.shape == [4, 4])
  }

  @Test func odometryFramesNeedTheirOwnPreparation() throws {
    let depth = try tracking("trackingDepth"), image = try tracking("trackingImage")
    func frame() throws -> OdometryFrame { try OdometryFrame(depth: depth, image: image) }
    func odometry(_ type: OdometryType, _ algorithm: OdometryAlgoType = .common) throws -> Odometry {
      try Odometry(otype: type, settings: settings(), algtype: algorithm)
    }
    let icp = try odometry(.depth), fast = try odometry(.depth, .fast), color = try odometry(.rgb)
    let (source, target) = (try frame(), try frame())
    try icp.prepareFrames(source, dstFrame: target)
    #expect(try icp.compute(source, dstFrame: target).rt.shape == [4, 4])
    // The source has no normals, the fast algorithm needs them, and neither frame has a gray image.
    rejected { _ = try icp.compute(target, dstFrame: source) }
    rejected { _ = try fast.compute(source, dstFrame: target) }
    #expect(try fast.compute(target, dstFrame: target).rt.shape == [4, 4])
    rejected { _ = try color.compute(source, dstFrame: target) }
    let (first, second) = (try frame(), try frame())
    try color.prepareFrames(first, dstFrame: second)
    #expect(try color.compute(first, dstFrame: second).rt.shape == [4, 4])
    rejected { _ = try color.compute(second, dstFrame: first) }
    rejected { _ = try icp.compute(first, dstFrame: second) }
    rejected { _ = try color.compute(frame(), dstFrame: frame()) }
    // A frame can be prepared for each of them in turn.
    try icp.prepareFrames(first, dstFrame: second)
    #expect(try icp.compute(first, dstFrame: second).rt.shape == [4, 4])

    // Without depth, the fast algorithm has no normals to compare.
    rejected { _ = try odometry(.rgb, .fast).compute(depth, srcRGB: image, dstDepth: depth, dstRGB: image) }
  }

  @Test func odometryPyramidsFitTheirSettings() throws {
    let depth = try tracking("trackingDepth"), image = try tracking("trackingImage")
    for type in [OdometryType.rgb, .rgbDepth] {
      rejected { _ = try Odometry(otype: type, settings: settings(gradients: [5]), algtype: .common) }
      _ = try Odometry(otype: type, settings: settings(gradients: [5, 8, 9]), algtype: .common)
    }
    let icp = try Odometry(otype: .depth, settings: settings(gradients: [5]), algtype: .common)
    #expect(try icp.compute(depth, dstDepth: depth).rt.shape == [4, 4])

    let deep = try Odometry(otype: .depth, settings: settings(iterations: [3, 3, 3]), algtype: .common)
    let color = try Odometry(otype: .rgb, settings: settings(iterations: [3, 3, 3], gradients: [5, 5, 5]), algtype: .common)
    let shallow = try Odometry(otype: .rgb, settings: settings(), algtype: .common)
    func frame() throws -> OdometryFrame { try OdometryFrame(depth: depth, image: image) }
    let two = try frame()
    try icp.prepareFrame(two)
    rejected { try color.prepareFrame(two) }
    rejected { try color.prepareFrames(two, dstFrame: frame()) }
    rejected { try color.prepareFrames(frame(), dstFrame: two) }
    // A frame that already has more levels than needed is fine, unless it has too few gradient limits.
    let three = try frame()
    try deep.prepareFrame(three)
    try shallow.prepareFrame(three)
    #expect(try shallow.compute(three, dstFrame: three).rt.shape == [4, 4])
    let gray = try frame()
    try color.prepareFrame(gray)
    rejected { try shallow.prepareFrame(gray) }
  }

  @Test func odometryNormalsMatchTheDepth() throws {
    let depth = try tracking("trackingDepth")
    let size = [depth.rows, depth.cols]
    for shape in [[3, 3], [size[0] - 1, size[1]], [size[0], size[1] + 1], [size[1], size[0]]] {
      let normals = try Mat(shape: shape, depth: .float32, channels: 4)
      rejected { _ = try OdometryFrame(depth: depth, normals: normals) }
    }
    let odometry = try Odometry(otype: .depth, settings: settings(), algtype: .common)
    let computed = try OdometryFrame(depth: depth)
    try odometry.prepareFrame(computed)
    let frame = try OdometryFrame(depth: depth, normals: computed.getNormals())
    try odometry.prepareFrame(frame)
    #expect(try odometry.compute(frame, dstFrame: computed).rt.shape == [4, 4])
  }
}
