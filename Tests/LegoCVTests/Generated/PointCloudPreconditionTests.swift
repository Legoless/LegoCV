import Testing
@testable import LegoCV

extension PreconditionTests {
  @Test func odometrySettingsRoundTripEveryPyramidLevel() throws {
    let settings = try OdometrySettings()
    try settings.setIterCounts([7, 5, 3, 2])
    try settings.setMinGradientMagnitudes([1.25, 2.5, 3.75, 4])
    let counts = try settings.getIterCounts()
    let gradients = try settings.getMinGradientMagnitudes()
    try expectNumbers(counts.map(Double.init) + gradients.map(Double.init), "pyramidLevels")
    try settings.setIterCounts(counts)
    try settings.setMinGradientMagnitudes(gradients)
    #expect(try settings.getIterCounts() == counts)
    #expect(try settings.getMinGradientMagnitudes() == gradients)
    rejected { try settings.setIterCounts([Int.max]) }
  }

  @Test func registeredDepthRequiresEnoughRowsAndColumns() throws {
    let camera = try fixture("Generated/depthCamera")
    let depth = try fixture("Generated/guardDepth")
    let pose = try fixture("Generated/identityPose")
    func register(_ width: Int, _ height: Int) throws -> Mat {
      try CV.registerDepth(camera, registeredCameraMatrix: camera, registeredDistCoeffs: Mat(), rt: pose,
                           unregisteredDepth: depth, outputImagePlaneSize: Size(width: width, height: height))
    }
    rejected { _ = try register(depth.cols, depth.rows - 1) }
    rejected { _ = try register(depth.cols - 1, depth.rows + 1) }
    try expect(register(depth.cols, depth.rows), matches: "Generated/guardRegistered")
    try expect(register(depth.cols + 1, depth.rows + 1), matches: "Generated/guardRegisteredLarger")
  }

  @Test func sparsePixelsAndNormalsMustFitTheDepthImage() throws {
    let k = try fixture("Generated/depthCamera"), depth = try fixture("Generated/guardDepth")
    let pixels = try Mat(rows: 2, cols: 1, channels: 2, elements: [Float(0), 0, 9, 7])
    for pair in [[Float(-1), 0], [10, 0], [0, 8], [0, .nan]] {
      let outside = try Mat(rows: 1, cols: 1, channels: 2, elements: pair)
      rejected { _ = try CV.depthTo3dSparse(depth, inK: k, inPoints: outside) }
    }
    rejected { _ = try CV.depthTo3dSparse(depth, inK: Mat(), inPoints: pixels) }
    rejected { _ = try CV.depthTo3dSparse(depth, inK: k, inPoints: Mat()) }
    rejected { _ = try CV.depthTo3dSparse(pixels, inK: k, inPoints: pixels) }
    // The projected coordinates are products of single-precision rays and depth.
    try expect(CV.depthTo3dSparse(depth, inK: k, inPoints: pixels), matches: "Generated/guardSparse",
               Tolerance(maximum: 5e-7, share: 1))

    let points = try CV.depthTo3d(depth, K: k)
    let computer = try RgbdNormals.create(rows: 8, cols: 10, depth: 5, K: k, windowSize: 3, method: .crossProduct) // CV_32F
    let short = try points.region(rows: 0..<7, cols: 0..<10)
    rejected { _ = try computer.apply(short) }
    let normals = try computer.apply(points)
    #expect(normals.shape == points.shape && normals.channels == 4)
    rejected { _ = try CV.findPlanes(points, normals: short, blockSize: 4) }
    rejected { _ = try CV.findPlanes(points, normals: normals, blockSize: 0) }
    let result = try CV.findPlanes(points, normals: normals, blockSize: 4, minSize: 16)
    #expect(result.mask.shape == depth.shape)
  }

  @Test func volumesUseSingleChannelDepthAndAFullPose() throws {
    let settings = try VolumeSettings()
    try settings.setIntegrateWidth(32)
    try settings.setIntegrateHeight(24)
    try settings.setDepthFactor(1)
    try settings.setVoxelSize(0.0625)
    try settings.setTsdfTruncateDistance(0.1875)
    try settings.setVolumeResolution(Mat(rows: 3, cols: 1, elements: [Int32(16), 12, 16]))
    let k = try Mat(rows: 3, cols: 3, elements: [Float(32), 0, 15.5, 0, 31, 11.5, 0, 0, 1])
    try settings.setCameraIntegrateIntrinsics(k)
    let pose = try fixture("Generated/identityPose")
    let depth = try Mat(rows: 24, cols: 32, elements: [Float](repeating: 1.03125, count: 24 * 32))
    let color = try Mat(rows: 24, cols: 32, depth: .float32, channels: 3)
    let points = try Mat(rows: 24, cols: 32, depth: .float32, channels: 4)
    let volume = try Volume(settings: settings)
    rejected { try volume.integrate(depth, pose: k) }
    rejected { try volume.integrate(color, pose: pose) }
    rejected { try volume.integrate(points, pose: pose) }
    rejected { try volume.integrate(OdometryFrame(depth: points), pose: pose) }
    rejected { try volume.integrate(OdometryFrame(depth: depth), pose: k) }
    try volume.integrate(depth, pose: pose)
    try volume.integrate(OdometryFrame(depth: depth), pose: pose)
    let colored = try Volume(vtype: .colorTsdf, settings: settings)
    rejected { try colored.integrate(points, image: color, pose: pose) }
    rejected { try colored.integrate(Mat(), image: color, pose: pose) }
    rejected { try colored.integrate(depth, image: color, pose: k) }
    rejected { try colored.integrate(depth, image: color.region(rows: 0..<23, cols: 0..<32), pose: pose) }
    try colored.integrate(depth, image: color, pose: pose)
  }

  @Test func octreeKeepsItsLastPointUntilClear() throws {
    // A column of three-channel points needs a row view before OpenCV transposes it.
    let cloud = try Mat(rows: 3, cols: 1, channels: 3, elements: [Float(0), 0, 0, 0, 0, 0, 1.5, 1, 1])
    let tree = try Octree.createWithResolution(0.25, pointCloud: cloud)
    let first = Point3f(), last = Point3f(x: 1.5, y: 1, z: 1)
    #expect(try tree.isPointInBound(first))
    #expect(try !tree.getPointCloudByOctree().restoredPointCloud.isEmpty)
    for k in [0, -1] { rejected { _ = try tree.KNNSearch(first, K: k) } }
    #expect(try tree.KNNSearch(first, K: 1).squareDists.elements() == [Float(0)])
    #expect(try tree.deletePoint(first))
    #expect(try !tree.deletePoint(first))
    rejected { _ = try tree.deletePoint(last) }
    #expect(try tree.insertPoint(first))
    #expect(try tree.deletePoint(last))
    #expect(try tree.insertPoint(first))
    // Deleting one coordinate removes every copy of it.
    rejected { _ = try tree.deletePoint(first) }
    #expect(try tree.radiusNNSearch(first, radius: 0.1).result == 2)
    try tree.clear()
    #expect(try tree.empty())
    rejected { _ = try tree.isPointInBound(first) }
    rejected { _ = try tree.getPointCloudByOctree() }
    rejected { _ = try tree.insertPoint(first) }
    rejected { _ = try tree.deletePoint(first) }
  }
}
