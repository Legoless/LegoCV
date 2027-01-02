import LegoCV
import Testing

@Suite(.checksKeptArguments) struct PtcloudVolumeTests {
  private func input(_ name: String) throws -> Mat { try fixture("Generated/ptcloud/\(name)") }

  private func settings() throws -> VolumeSettings {
    let v = try VolumeSettings()
    try v.setIntegrateWidth(32)
    try v.setIntegrateHeight(24)
    try v.setRaycastWidth(14)
    try v.setRaycastHeight(10)
    try v.setDepthFactor(1)
    try v.setVoxelSize(0.0625)
    try v.setTsdfTruncateDistance(0.1875)
    try v.setGradientDeltaFactor(0.75)
    try v.setVolumeUnitHideThreshold(5)
    try v.setMaxDepth(3)
    try v.setMaxWeight(19)
    try v.setRaycastStepFactor(0.5)
    try v.setVolumePose(input("volumeOrigin"))
    try v.setVolumeResolution(Mat(rows: 3, cols: 1, elements: [Int32(16), 12, 16]))
    try v.setCameraIntegrateIntrinsics(input("integrateK"))
    try v.setCameraRaycastIntrinsics(input("raycastK"))
    return v
  }

  @Test func volumeGeometryCameraAndSamplingSettings() throws {
    let v = try settings()
    try v.setVolumeResolution(paddedCameraRows(Mat(rows: 3, cols: 1, elements: [Int32(16), 12, 16])))
    try expect(v.getVolumePose(), matches: "Generated/ptcloud/volumeOrigin")
    try expect(v.getVolumeResolution(), matches: "Generated/ptcloud/volumeResolution")
    try expect(v.getVolumeStrides(), matches: "Generated/ptcloud/volumeStrides")
    try expect(v.getCameraIntegrateIntrinsics(), matches: "Generated/ptcloud/integrateK")
    try expect(v.getCameraRaycastIntrinsics(), matches: "Generated/ptcloud/raycastK")
    let sizes = try [v.getIntegrateWidth(), v.getIntegrateHeight(), v.getRaycastWidth(), v.getRaycastHeight()]
    let distances = try [v.getDepthFactor(), v.getVoxelSize(), v.getTsdfTruncateDistance(), v.getGradientDeltaFactor()]
    let more = try [Double(v.getVolumeUnitHideThreshold()), Double(v.getMaxDepth()), Double(v.getMaxWeight()),
                    Double(v.getRaycastStepFactor()), Double(VolumeType.colorTsdf.rawValue),
                    Double(Volume.BoundingBoxPrecision.volumeUnit.rawValue)]
    try expectNumbers(sizes.map(Double.init) + distances.map(Double.init) + more, "ptcloud/volumeSettings")
    #expect(VolumeType(rawValue: 2) == .colorTsdf)
    #expect(Volume.BoundingBoxPrecision(rawValue: 0) == .volumeUnit)
  }

  // Extraction order depends on which worker finishes a group of voxels first.
  // Sort by position and carry each normal and color along with its own point.
  private func checkSurface(_ name: String, _ points: Mat, _ normals: Mat, _ colors: Mat? = nil) throws {
    try #require(points.cols == 1 && points.channels == 4 && points.rows > 0)
    let xyz = try points.elements(as: Float.self)
    let order = (0..<points.rows).sorted { a, b in
      let i = a * 4, j = b * 4
      return (xyz[i], xyz[i + 1], xyz[i + 2]) < (xyz[j], xyz[j + 1], xyz[j + 2])
    }
    func sorted(_ m: Mat) throws -> Mat {
      try #require(m.shape == points.shape && m.channels == 4)
      let values = try m.elements(as: Float.self)
      let ordered = order.flatMap { values[(4 * $0)..<(4 * $0 + 4)] }
      return try Mat(rows: m.rows, cols: 1, channels: 4, elements: ordered)
    }
    // Linear interpolation of signed distances is in Float. Gradient normalization
    // and interpolating colors in the range 0...255 amplify its rounding error.
    try expectDepth(sorted(points), name + "Points", tolerance: 2e-6)
    try expectDepth(sorted(normals), name + "Normals", tolerance: 2e-5)
    if let colors { try expectDepth(sorted(colors), name + "Colors", tolerance: 1e-4) }
  }

  private func checkRays(_ points: Mat, _ normals: Mat, _ pointName: String, _ normalName: String) throws {
    // The distance field and subvoxel ray steps use Float, followed by normalized finite differences.
    try expectDepth(points, pointName, tolerance: 2e-6)
    try expectDepth(normals, normalName, tolerance: 2e-5)
  }

  @Test func depthIntegrationRaycastsExtractionAndReset() throws {
    let volume = try Volume(settings: settings())
    let pose = try input("cameraPose")
    try volume.integrate(input("volumeDepth"), pose: pose)
    let full = try volume.raycast(pose)
    let small = try volume.raycast(pose, height: 8, width: 10, K: input("smallerK"))
    let surface = try volume.fetchPointsNormals()
    let normals = try volume.fetchNormals(input("volumeSamples"))
    try expect(volume.getBoundingBox(.volumeUnit), matches: "Generated/ptcloud/volumeBounds")
    let visible = try volume.getVisibleBlocks(), units = try volume.getTotalVolumeUnits()
    try volume.reset()
    let cleared = try volume.fetchPointsNormals()
    try checkRays(full.points, full.normals, "rays", "rayNormals")
    try checkRays(small.points, small.normals, "smallRays", "smallNormals")
    try checkSurface("volumeSurface", surface.points, surface.normals)
    // The same finite-difference normal calculation is used at explicit query points.
    try expectDepth(normals, "sampleNormals", tolerance: 2e-5)

    let hashSettings = try VolumeSettings(volumeType: .hashTsdf)
    try hashSettings.setVolumeResolution(Mat(rows: 3, cols: 1, elements: [Int32(4), 4, 4]))
    let hash = try Volume(vtype: .hashTsdf, settings: hashSettings)
    try hash.setEnableGrowth(false)
    let disabled = try hash.getEnableGrowth()
    try hash.setEnableGrowth(true)
    let state = try [visible, units, cleared.points.isEmpty ? 1 : 0, cleared.normals.isEmpty ? 1 : 0,
                     disabled ? 1 : 0, hash.getEnableGrowth() ? 1 : 0]
    try expectNumbers(state.map(Double.init), "ptcloud/volumeState")
  }

  @Test func coloredFramesAndSeparateDepthAndColorBuffers() throws {
    let color = try Volume(vtype: .colorTsdf, settings: settings())
    let depth = try input("volumeDepth"), image = try input("volumeImage"), pose = try input("cameraPose")
    try color.integrate(OdometryFrame(depth: depth, image: image), pose: pose)
    let frame = try color.raycastColor(pose)
    try color.reset()
    try color.integrate(depth, image: image, pose: pose)
    let small = try color.raycastColor(pose, height: 8, width: 10, K: input("smallerK"))
    try checkRays(frame.points, frame.normals, "colorRays", "colorNormals")
    try checkRays(small.points, small.normals, "colorSmallRays", "colorSmallNormals")
    // Color components are interpolated as Float in the range 0...255.
    try expectDepth(frame.colors, "colorsRaycast", tolerance: 1e-4)
    try expectDepth(small.colors, "colorSmall", tolerance: 1e-4)
    let surface = try color.fetchPointsNormalsColors()
    try checkSurface("colored", surface.points, surface.normals, surface.colors)
  }

  @Test func rejectsInvalidVolumeDimensionsAndNonAdvancingRaySteps() throws {
    let v = try VolumeSettings()
    #expect(throws: OpenCVError.self) { try v.setVolumeResolution(Mat(rows: 3, cols: 1, elements: [Int32(16), 0, 8])) }
    #expect(throws: OpenCVError.self) { try v.setVoxelSize(-1) }
    #expect(throws: OpenCVError.self) { try v.setRaycastStepFactor(0) }
    #expect(throws: OpenCVError.self) { try v.setTsdfTruncateDistance(0) }
    #expect(throws: OpenCVError.self) { try v.setDepthFactor(0) }
  }

  @Test func unsupportedVolumeInputsThrow() throws {
    let volume = try Volume(settings: settings())
    let pose = try input("cameraPose")
    #expect(throws: OpenCVError.self) { try volume.integrate(Mat(), pose: pose) }
    #expect(throws: OpenCVError.self) { try volume.getBoundingBox(.voxel) }
    #expect(throws: OpenCVError.self) { try volume.fetchPointsNormalsColors() }
    #expect(throws: OpenCVError.self) { try volume.fetchNormals(input("depthImage")) }
    #expect(throws: OpenCVError.self) { try volume.raycast(pose, height: 0, width: 4, K: input("smallerK")) }
    let color = try Volume(vtype: .colorTsdf, settings: settings())
    let depth = try input("volumeDepth")
    #expect(throws: OpenCVError.self) { try color.integrate(depth, pose: pose) }
    #expect(throws: OpenCVError.self) { try color.integrate(depth, image: input("depthImage"), pose: pose) }
    #expect(throws: OpenCVError.self) { try OdometryFrame(depth: depth, image: input("depthImage")) }
    #expect(throws: OpenCVError.self) { try volume.integrate(depth, pose: input("smallerK")) }
  }
}
