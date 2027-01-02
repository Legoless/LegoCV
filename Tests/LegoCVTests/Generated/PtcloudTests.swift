import LegoCV
import Testing

@Suite(.checksKeptArguments) struct PtcloudTests {
  @Test func missingRootsInvalidNeighborCountsAndPyramidsThrow() throws {
    let points = try Mat(rows: 2, cols: 3, elements: [Float(0), 0, 0, 1.5, 1, 1])
    let tree = try Octree.createWithResolution(0.25, pointCloud: points)
    #expect(throws: OpenCVError.self) { try tree.KNNSearch(Point3f(), K: 0) }
    try tree.clear()
    #expect(throws: OpenCVError.self) { try tree.isPointInBound(Point3f()) }
    #expect(throws: OpenCVError.self) { try tree.deletePoint(Point3f()) }
    #expect(throws: OpenCVError.self) { try tree.getPointCloudByOctree() }
    #expect(throws: OpenCVError.self) { try tree.insertPoint(Point3f(x: 1, y: 1, z: 1)) }
    let frame = try OdometryFrame()
    #expect(throws: OpenCVError.self) { try frame.getPyramidAt(.other(-1), level: 0) }
  }
}

extension PtcloudTests {
  @Test func octreeSearchAndMutation() throws {
    let points = try fixture("Generated/ptcloud/points"), colors = try fixture("Generated/ptcloud/colors")
    let colored = try Octree.createWithResolution(0.25, pointCloud: points, colors: colors)
    let plain = try Octree.createWithResolution(0.25, pointCloud: points)
    let restored = try colored.getPointCloudByOctree()
    try expect(restored.restoredPointCloud, matches: "Generated/ptcloud/voxelPoints")
    try expect(restored.restoredColor, matches: "Generated/ptcloud/voxelColors")
    let query = Point3f(x: 0.8, y: 0.6, z: 0.2)
    // Float dot products for squared distances may use fused operations.
    let rounding = Tolerance(maximum: 3e-7, share: 1)
    let nearest = try plain.KNNSearch(query, K: 4)
    try expect(nearest.points, matches: "Generated/ptcloud/nearest")
    try expect(nearest.squareDists, matches: "Generated/ptcloud/nearestSquared", rounding)
    let within = try plain.radiusNNSearch(query, radius: 1.15)
    try expect(within.points, matches: "Generated/ptcloud/radius")
    try expect(within.squareDists, matches: "Generated/ptcloud/radiusSquared", rounding)
    let found = try colored.radiusNNSearchWithColors(query, radius: 1.5)
    try expect(found.points, matches: "Generated/ptcloud/radiusColored")
    try expect(found.colors, matches: "Generated/ptcloud/radiusColors")
    try expect(found.squareDists, matches: "Generated/ptcloud/radiusColoredSquared", rounding)
    let point = Point3f(x: 2.5, y: 1.25, z: 0.5)
    let inside = try colored.isPointInBound(point)
    let outside = try colored.isPointInBound(Point3f(x: 8, y: 1, z: 0))
    let inserted = try colored.insertPoint(point, color: Point3f(x: 0.25, y: 0.5, z: 0.75))
    let removed = try colored.deletePoint(point)
    let again = try colored.deletePoint(point)
    try colored.clear()
    #expect(throws: OpenCVError.self) { try colored.getPointCloudByOctree() }
    #expect(throws: OpenCVError.self) { try colored.isPointInBound(point) }
    let state = try [plain.empty() ? 1 : 0]
    let changes = try [inside, outside, inserted, removed, again, colored.empty()].map { $0 ? 1 : 0 }
    try expectNumbers((state + [within.result, found.result] + changes).map(Double.init), "ptcloud/octree")
    // The bridge refuses this cloud before the call. Native 5.1.0 refuses it too, as out of bounds.
    #expect(throws: OpenCVError.self) { try Octree.createWithDepth(4, pointCloud: points, colors: colors) }
    try expectNumbers([Double(Code.badArgument)], "ptcloud/depthStatus")
  }

  @Test func nativeDeletionLeavesTheOldColorInASharedVoxel() throws {
    let points = try Mat(rows: 3, cols: 1, channels: 3, elements: [Float(0.125), 0, 0, 0.5, 0, 0, 3.125, 1, 0])
    let colors = try Mat(rows: 3, cols: 1, channels: 3, elements: [Float(1), 0, 0, 0, 1, 0, 0, 0, 1])
    let tree = try Octree.createWithResolution(1, pointCloud: points, colors: colors)
    let green = Point3f(x: 0.5, y: 0, z: 0)
    let before = try tree.radiusNNSearchWithColors(green, radius: 0.125)
    let removed = try tree.deletePoint(Point3f(x: 0.125, y: 0, z: 0))
    let after = try tree.radiusNNSearchWithColors(green, radius: 0.125)
    try expectNumbers([Double(before.result), removed ? 1 : 0, Double(after.result)], "ptcloud/sharedVoxel")
    for (name, result) in [("green", before), ("remaining", after)] {
      try expect(result.points, matches: "Generated/ptcloud/\(name)Point")
      try expect(result.colors, matches: "Generated/ptcloud/\(name)Color")
      try expect(result.squareDists, matches: "Generated/ptcloud/\(name)Distance")
    }
    let restored = try tree.getPointCloudByOctree()
    try expect(restored.restoredPointCloud, matches: "Generated/ptcloud/remainingVoxels")
    try expect(restored.restoredColor, matches: "Generated/ptcloud/remainingVoxelColors")
    // Revisit the documented limitation when OpenCV fixes its color list.
    #expect(try before.colors.elements(as: Float.self) == [0, 1, 0])
    #expect(try after.colors.elements(as: Float.self) == [1, 0, 0])
  }

  @Test func filteringSpacingAndBounds() throws {
    let points = try fixture("Generated/ptcloud/points")
    try CV.setRNGSeed(213)
    let stats = try CV.removeStatisticalOutliers(points, meanK: 3, stddevMulThresh: 1.2)
    try expect(stats.outputCloud, matches: "Generated/ptcloud/statistical")
    try expect(stats.keptIndices, matches: "Generated/ptcloud/statisticalIndices")
    let distances = try CV.removeRadiusOutliers(points, radius: 1.3, minNeighbors: 2)
    try expect(distances.outputCloud, matches: "Generated/ptcloud/radiusKept")
    try expect(distances.keptIndices, matches: "Generated/ptcloud/radiusIndices")
    let box = try CV.boundingBox3D(points)
    try expect(box.minBound, matches: "Generated/ptcloud/minimum")
    try expect(box.maxBound, matches: "Generated/ptcloud/maximum")
    // The oriented box uses single-precision PCA. Sphere and spacing also use Float distances.
    let rounding = Tolerance(maximum: 2e-6, share: 1)
    let oriented = try CV.orientedBoundingBox3D(points)
    try expect(oriented.center, matches: "Generated/ptcloud/center", rounding)
    try expect(oriented.axes, matches: "Generated/ptcloud/axes", rounding)
    try expect(oriented.halfExtents, matches: "Generated/ptcloud/extents", rounding)
    let sphere = try CV.approxEnclosingSphere3D(points)
    try expect(sphere.center, matches: "Generated/ptcloud/sphere", rounding)
    try expectNumbers([sphere.result, Double(CV.estimateMedianSpacing(points))], "ptcloud/measures",
                      tolerance: rounding.maximum)
  }

  @Test func surfaceOrientationsAndBallPivoting() throws {
    let plane = try fixture("Generated/ptcloud/plane"), original = try fixture("Generated/ptcloud/mixedNormals")
    var normals = original, consistent = original
    try CV.orientNormals(plane, normals: &normals, viewpoint: Point3f(x: 0, y: 0, z: 5))
    try CV.orientNormalsConsistent(plane, normals: &consistent, k: 4)
    try expect(normals, matches: "Generated/ptcloud/oriented")
    try expect(consistent, matches: "Generated/ptcloud/consistent")
    try expect(original, matches: "Generated/ptcloud/mixedNormals")
    let radii = try Mat(rows: 1, cols: 2, elements: [Float(0.83), 1.4])
    let mesh = try CV.createMeshBPA(plane, normals: normals, radii: radii)
    try expect(mesh.vertices, matches: "Generated/ptcloud/vertices")
    try expect(mesh.triangles, matches: "Generated/ptcloud/triangles")
  }

  @Test func rejectsMismatchedColorsNormalsAndFilterSizes() throws {
    let points = try fixture("Generated/ptcloud/points")
    let short = try Mat(rows: 2, cols: 3, depth: .float32)
    #expect(throws: OpenCVError.self) { try Octree.createWithResolution(0.5, pointCloud: points, colors: short) }
    #expect(throws: OpenCVError.self) { try CV.removeStatisticalOutliers(points, meanK: 0) }
    #expect(throws: OpenCVError.self) { try CV.removeRadiusOutliers(points, radius: -1) }
    #expect(throws: OpenCVError.self) { try CV.createMeshBPA(points, normals: short) }
    var normals = short
    #expect(throws: OpenCVError.self) { try CV.orientNormals(points, normals: &normals, viewpoint: Point3f()) }
    #expect(throws: OpenCVError.self) {
      try Octree.createWithResolution(0.5, pointCloud: points).radiusNNSearchWithColors(Point3f(), radius: 1)
    }
  }
}
