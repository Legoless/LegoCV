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
    refused { try settings.setIterCounts([Int.max]) }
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
    // Three channels would be read as three times as many columns.
    let wide = try Mat(rows: depth.rows, cols: depth.cols, depth: depth.depth, channels: 3)
    rejected {
      _ = try CV.registerDepth(camera, registeredCameraMatrix: camera, registeredDistCoeffs: Mat(), rt: pose,
                               unregisteredDepth: wide, outputImagePlaneSize: Size(width: depth.cols, height: depth.rows))
    }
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
    for size in [(8, 9), (9, 10), (1, 1)] {
      let mask = try Mat(rows: size.0, cols: size.1)
      rejected { _ = try CV.depthTo3d(depth, K: k, mask: mask) }
    }
    let rows = try k.region(rows: 0..<2, cols: 0..<3), twice = try Mat(rows: depth.rows, cols: depth.cols, depth: .float32, channels: 2)
    for camera in [Mat(), rows] { rejected { _ = try CV.depthTo3dSparse(depth, inK: camera, inPoints: pixels) } }
    rejected { _ = try CV.depthTo3dSparse(twice, inK: k, inPoints: pixels) }
    rejected { _ = try CV.depthTo3dSparse(depth, inK: k, inPoints: Mat()) }
    rejected { _ = try CV.depthTo3dSparse(pixels, inK: k, inPoints: pixels) }
    // The projected coordinates are products of single-precision rays and depth.
    try expect(CV.depthTo3dSparse(depth, inK: k, inPoints: pixels), matches: "Generated/guardSparse",
               Tolerance(maximum: 5e-7, share: 1))

    let points = try CV.depthTo3d(depth, K: k)
    let computer = try RgbdNormals.create(8, cols: 10, depth: .float32, K: k, windowSize: 3, method: .crossProduct)
    let short = try points.region(rows: 0..<7, cols: 0..<10)
    rejected { _ = try computer.apply(short) }
    let normals = try computer.apply(points)
    #expect(normals.shape == points.shape && normals.channels == 4)
    let fewer = try normals.region(rows: 0..<7, cols: 0..<10), slim = try normals.region(rows: 0..<8, cols: 0..<9)
    for wrong in [fewer, slim] { rejected { _ = try CV.findPlanes(points, normals: wrong, blockSize: 4) } }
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

  @Test(arguments: [VolumeType.colorTsdf, .colorHashTsdf])
  func colorVolumesNeedThreeFloatChannels(_ type: VolumeType) throws {
    let settings = try VolumeSettings(volumeType: type)
    try settings.setIntegrateWidth(32)
    try settings.setIntegrateHeight(24)
    try settings.setDepthFactor(1)
    try settings.setVoxelSize(0.0625)
    try settings.setTsdfTruncateDistance(0.1875)
    try settings.setVolumeResolution(Mat(rows: 3, cols: 1, elements: [Int32(16), 16, 16]))
    try settings.setCameraIntegrateIntrinsics(Mat(rows: 3, cols: 3, elements: [Float(32), 0, 15.5, 0, 31, 11.5, 0, 0, 1]))
    let pose = try fixture("Generated/identityPose")
    let depth = try Mat(rows: 24, cols: 32, elements: [Float](repeating: 1.03125, count: 24 * 32))
    let volume = try Volume(vtype: type, settings: settings)
    func image(_ depth: Mat.Depth, _ channels: Int) throws -> Mat { try Mat(rows: 24, cols: 32, depth: depth, channels: channels) }
    for (kind, channels) in [(Mat.Depth.float32, 1), (.float32, 2), (.float32, 4), (.uint8, 3), (.uint8, 1), (.float64, 3)] {
      let wrong = try image(kind, channels)
      rejected { try volume.integrate(depth, image: wrong, pose: pose) }
      rejected { try volume.integrate(OdometryFrame(depth: depth, image: wrong), pose: pose) }
    }
    rejected { try volume.integrate(depth, image: Mat(), pose: pose) }
    rejected { try volume.integrate(OdometryFrame(depth: depth), pose: pose) }
    let colors = try image(.float32, 3)
    try volume.integrate(depth, image: colors, pose: pose)
    try volume.integrate(OdometryFrame(depth: depth, image: colors), pose: pose)
    // Volumes without color ignore the image of a frame, whatever its type.
    let plain = try Volume(vtype: type == .colorTsdf ? .tsdf : .hashTsdf, settings: settings)
    for (kind, channels) in [(Mat.Depth.uint8, 3), (.uint8, 1), (.float32, 4)] {
      try plain.integrate(OdometryFrame(depth: depth, image: image(kind, channels)), pose: pose)
    }
  }

  @Test func normalEstimatorsKeepAtLeastOneRowAndColumn() throws {
    let k = try fixture("Generated/depthCamera")
    for method in [RgbdNormals.RgbdNormalsMethod.fals, .linemod, .sri, .crossProduct] {
      let estimator = try RgbdNormals.create(8, cols: 10, depth: .float32, K: k, windowSize: 3, method: method)
      for size in [0, -1] {
        rejected { try estimator.setRows(size) }
        rejected { try estimator.setCols(size) }
      }
      try estimator.setRows(2)
      try estimator.setCols(2)
      try estimator.cache()
      #expect(try estimator.getRows() == 2 && estimator.getCols() == 2)
      // SRI divides by the steps between rows and columns.
      let points = try Mat(rows: 2, cols: 1, depth: .float32, channels: 4)
      try estimator.setCols(1)
      if method == .sri {
        rejected { try estimator.cache() }
        rejected { _ = try estimator.apply(points) }
      } else {
        try estimator.cache()
      }
    }
  }

  @Test func rasterizedColorsUseExistingVertices() throws {
    let pose = try fixture("Generated/identityPose")
    let vertices = try Mat(rows: 3, cols: 3, elements: [Float(-1), -1, -2, 1, -1, -2, 0, 1, -2])
    var colors = try Mat(rows: 8, cols: 8, depth: .float32, channels: 3)
    var depth = try Mat(rows: 8, cols: 8, elements: [Float](repeating: 1, count: 64))
    func draw(_ indices: [Int32]) throws {
      let faces = try Mat(rows: 1, cols: 3, elements: indices)
      try CV.triangleRasterizeColor(vertices, indices: faces, colors: vertices, colorBuf: &colors, world2cam: pose,
                                    fovY: 1, zNear: 0.5, zFar: 8)
      try CV.triangleRasterize(vertices, indices: faces, colors: vertices, colorBuf: &colors, depthBuf: &depth,
                               world2cam: pose, fovY: 1, zNear: 0.5, zFar: 8)
    }
    for indices in [[0, 1, 3], [-1, 1, 2], [0, .max, 2]] as [[Int32]] {
      rejected { try draw(indices) }
      let faces = try Mat(rows: 1, cols: 3, elements: indices)
      rejected {
        try CV.triangleRasterize(vertices, indices: faces, colors: vertices, colorBuf: &colors, depthBuf: &depth,
                                 world2cam: pose, fovY: 1, zNear: 0.5, zFar: 8)
      }
    }
    try draw([0, 1, 2])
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
    #expect(try tree.KNNSearch(first, K: 2).squareDists.isEmpty)
    #expect(try tree.radiusNNSearch(first, radius: 1).result == 0)
    rejected { _ = try tree.isPointInBound(first) }
    rejected { _ = try tree.getPointCloudByOctree() }
    rejected { _ = try tree.insertPoint(first) }
    rejected { _ = try tree.deletePoint(first) }
  }

  @Test func octreeRefusesCloudsOutsideItsCube() throws {
    let shape: [Float] = [0.1, 0.1, 0.1, 0.9, 0.2, 0.3, 0.4, 0.95, 0.6, 0.5, 0.5, 0.5]
    func cloud(_ scale: Float = 1) throws -> Mat { try Mat(rows: 4, cols: 3, elements: shape.map { $0 * scale }) }
    // The cloud is 0.85 wide, so its cube has a side of 1.
    for resolution in [1, 5, 0, -1, 1e-12, .infinity, .nan] {
      rejected { _ = try Octree.createWithResolution(resolution, pointCloud: cloud()) }
    }
    for scale in [0.05, 0.2, 0.5] as [Float] {
      for resolution in [0.005, 0.1, 0.5] {
        rejected { _ = try Octree.createWithResolution(resolution, pointCloud: cloud(scale)) }
      }
    }
    for scale in [0.2, 1, 4] as [Float] { rejected { _ = try Octree.createWithDepth(3, pointCloud: cloud(scale)) } }
    for value in [Float.nan, .infinity, -.infinity, .greatestFiniteMagnitude] {
      let invalid = try Mat(rows: 2, cols: 3, elements: [0, 0, 0, value, 1, 1])
      rejected { _ = try Octree.createWithResolution(0.25, pointCloud: invalid) }
    }
    rejected { _ = try Octree.createWithResolution(0.25, pointCloud: Mat()) }

    for resolution in [0.01, 0.1, 0.5, 0.99] {
      let tree = try Octree.createWithResolution(resolution, pointCloud: cloud())
      #expect(try tree.radiusNNSearch(Point3f(x: 0.5, y: 0.5, z: 0.5), radius: 1).result == 4)
    }
    // One place needs no extent, and the cube is then 1 wide.
    let single = try Mat(rows: 2, cols: 3, elements: [Float(7), -3, 0.5, 7, -3, 0.5])
    let place = Point3f(x: 7, y: -3, z: 0.5)
    for tree in [try Octree.createWithResolution(0.5, pointCloud: single), try Octree.createWithDepth(3, pointCloud: single)] {
      #expect(try tree.radiusNNSearch(place, radius: 0.1).result == 2)
    }
  }

  @Test func octreeFindsTheSamePointsAsAFullSearch() throws {
    // A grid from 0 to 1 touches the far face with a resolution of 0.25, where a point would get a wrong cell.
    let steps = (0...4).map { Float($0) / 4 }
    let points = steps.flatMap { x in steps.flatMap { y in steps.map { Point3f(x: x, y: y, z: $0) } } }
    let rows = try Mat(rows: points.count, cols: 3, elements: points.flatMap { [$0.x, $0.y, $0.z] })
    let columns = try CV.transpose(rows)
    for resolution in [0.25, 0.5] {
      for layout in [rows, columns] { rejected { _ = try Octree.createWithResolution(resolution, pointCloud: layout) } }
    }
    for (resolution, layout) in [(0.26, rows), (0.26, columns), (0.3, rows), (0.1, rows), (0.6, rows)] {
      let tree = try Octree.createWithResolution(resolution, pointCloud: layout)
      for center in points {
        let distances = points.map { point in
          let (x, y, z) = (point.x - center.x, point.y - center.y, point.z - center.z)
          return x * x + y * y + z * z
        }
        #expect(try tree.radiusNNSearch(center, radius: 0.3).result == distances.count { $0 <= 0.09 })
        #expect(try tree.KNNSearch(center, K: 1).squareDists.elements() == [Float(0)])
      }
    }
  }

  @Test func octreeInsertsOnlyInsideItsCube() throws {
    // The cube goes from 0 to 2.
    let cloud = try Mat(rows: 2, cols: 3, elements: [Float(0), 0, 0, 1.5, 1, 1])
    let tree = try Octree.createWithResolution(0.25, pointCloud: cloud)
    for outside in [Point3f(x: 2.5), Point3f(y: -0.5), Point3f(z: .nan)] { #expect(try !tree.insertPoint(outside)) }
    for face in [Point3f(x: 2), Point3f(x: 1, y: 2, z: 1), Point3f(z: 2)] {
      #expect(try tree.isPointInBound(face))
      rejected { _ = try tree.insertPoint(face) }
    }
    let inside = Point3f(x: 1.99, y: 1.99, z: 1.99)
    #expect(try tree.insertPoint(inside))
    #expect(try tree.radiusNNSearch(inside, radius: 0.01).result == 1)
    #expect(try tree.KNNSearch(inside, K: 1).squareDists.elements() == [Float(0)])
  }

  @Test func outlierFiltersFindTheRealNeighbors() throws {
    var state: UInt32 = 5
    let random = (0..<900).map { _ -> Float in
      state = state &* 1_664_525 &+ 1_013_904_223
      return Float(state >> 12) / Float(1 << 20)
    }
    /// Compares every pair of points.
    func kept(_ values: [Float], radius: Float, minNeighbors: Int) -> [Int32] {
      let points = stride(from: 0, to: values.count, by: 3).map { SIMD3(values[$0], values[$0 + 1], values[$0 + 2]) }
      return points.indices.filter { i in
        points.filter { (($0 - points[i]) * ($0 - points[i])).sum() <= radius * radius }.count > minNeighbors
      }.map { Int32($0) }
    }
    func filter(_ cloud: Mat, _ radius: Float) throws -> Mat {
      try CV.removeRadiusOutliers(cloud, radius: Double(radius), minNeighbors: 4).keptIndices
    }
    for scale in [0.01, 0.1, 0.2, 0.4] as [Float] {
      let cloud = try Mat(rows: 300, cols: 3, elements: random.map { $0 * scale })
      rejected { _ = try filter(cloud, 0.15 * scale) }
      rejected { _ = try CV.removeStatisticalOutliers(cloud) }
    }
    for scale in [0.6, 1, 10, 1000] as [Float] {
      let values = random.map { $0 * scale }
      let cloud = try Mat(rows: 300, cols: 3, elements: values)
      let expected = kept(values, radius: 0.15 * scale, minNeighbors: 4)
      for layout in try [cloud, CV.transpose(cloud), cloud.reshaped(to: [300, 1], channels: 3), paddedCameraRows(cloud)] {
        #expect(try filter(layout, 0.15 * scale).elements() == expected)
      }
      #expect(try CV.removeStatisticalOutliers(cloud).keptIndices.elementCount > 250)
    }
    // The last point lies on the far side of the cube.
    let line = try Mat(rows: 11, cols: 3, elements: (0...10).flatMap { [Float($0) / 10, 0, 0] })
    rejected { _ = try filter(line, 0.15) }
    let place = try Mat(rows: 6, cols: 3, elements: (0..<6).flatMap { _ in [Float(1), 2, 3] })
    #expect(try filter(place, 0.1).elementCount == 6)
    #expect(try filter(Mat(), 0.1).isEmpty)
    for value in [Float.nan, .infinity] {
      let broken = try Mat(rows: 2, cols: 3, elements: [0, 0, 0, value, 1, 1])
      rejected { _ = try filter(broken, 1) }
    }
  }

  @Test func objectsReadRegionsOfLargerMatrices() throws {
    func input(_ name: String) throws -> Mat { try fixture("Generated/ptcloud/\(name)") }
    /// Everything that the objects compute from matrices which pass through `layout`.
    func results(_ layout: (Mat) throws -> Mat) throws -> [[Float]] {
      var results = [[Float]]()
      let cloud = try input("points"), colors = try input("colors")
      let query = try Point3f(x: cloud.element(at: [0, 0]), y: cloud.element(at: [0, 1]), z: cloud.element(at: [0, 2]))
      let transposed = try [cloud, colors].map { try CV.transpose($0) }
      let vectors = try [cloud, colors].map { try $0.reshaped(to: [cloud.rows, 1], channels: 3) }
      for form in [[cloud, colors], transposed, vectors] {
        let tree = try Octree.createWithResolution(0.25, pointCloud: layout(form[0]), colors: layout(form[1]))
        let found = try tree.radiusNNSearchWithColors(query, radius: 2)
        #expect(found.result > 1)
        try results += [found.points.elements(), found.colors.elements(), found.squareDists.elements()]
      }
      let k = try input("depthK"), pose = try input("cameraPose"), dense = try input("dense")
      let normals = try RgbdNormals.create(8, cols: 10, depth: .float32, K: layout(k), windowSize: 3, method: .crossProduct)
      try results.append(normals.apply(layout(dense)).elements())

      let settings = try VolumeSettings(volumeType: .colorTsdf)
      try settings.setIntegrateWidth(32)
      try settings.setIntegrateHeight(24)
      try settings.setRaycastWidth(14)
      try settings.setRaycastHeight(10)
      try settings.setDepthFactor(1)
      try settings.setVoxelSize(0.0625)
      try settings.setTsdfTruncateDistance(0.1875)
      try settings.setMaxDepth(3)
      try settings.setVolumePose(layout(input("volumeOrigin")))
      try settings.setVolumeResolution(layout(Mat(rows: 3, cols: 1, elements: [Int32(16), 12, 16])))
      try settings.setCameraIntegrateIntrinsics(layout(input("integrateK")))
      try settings.setCameraRaycastIntrinsics(layout(input("raycastK")))
      let depth = try layout(input("volumeDepth")), image = try layout(input("volumeImage"))
      for frame in [false, true] {
        let volume = try Volume(vtype: .colorTsdf, settings: settings)
        if frame {
          try volume.integrate(OdometryFrame(depth: depth, image: image), pose: layout(pose))
        } else {
          try volume.integrate(depth, image: image, pose: layout(pose))
        }
        let rays = try volume.raycastColor(layout(pose), height: 8, width: 10, K: layout(input("smallerK")))
        try results += [rays.points.elements(), rays.colors.elements()]
      }

      let source = try layout(input("trackingDepth")), target = try layout(input("targetDepth"))
      let gray = try layout(input("trackingImage"))
      let odometry = try Odometry(otype: .rgbDepth, settings: self.settings(), algtype: .common)
      let motion = try odometry.compute(source, srcRGB: gray, dstDepth: target, dstRGB: gray)
      try results.append(motion.rt.elements(as: Double.self).map(Float.init))

      let pair = try ["left", "right"].map { try layout(fixture("Generated/stereo/\($0)")) }
      let matchers = try [StereoBM.create(numDisparities: 16, blockSize: 5), StereoSGBM.create(numDisparities: 16)] as [StereoMatcher]
      for matcher in matchers {
        try results.append(matcher.compute(pair[0], right: pair[1]).elements(as: Int16.self).map(Float.init))
      }
      return results.map { $0.map { $0.isNaN ? -12345 : $0 } }
    }
    let packed = try results { $0 }
    let padded = try withoutCopiedArguments { try results(paddedCameraRows) }
    #expect(padded.indices.filter { padded[$0] != packed[$0] } == [])
  }
}
