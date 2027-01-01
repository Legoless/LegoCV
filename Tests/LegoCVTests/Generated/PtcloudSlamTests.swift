import LegoCV
import Testing

@Suite(.checksKeptArguments) struct PtcloudSlamTests {
  private func parameters(_ p: CV.slam.OdometryParams) -> [Double] {
    [Double(p.minInitInliers), p.minInitParallaxDeg, Double(p.minInitPoints), p.hfRatioThresh,
     p.minGrowthParallaxDeg, p.essentialRansacThresh, p.essentialRansacConfidence, p.pnpReprojThresh,
     Double(p.pnpMinInliers), Double(p.pnpRansacIters), p.pnpConfidence, p.motionModelRadius,
     p.motionModelRadiusWide, Double(p.motionModelMinMatches), p.descProjThresh, Double(p.opticalFlowMinInliers),
     Double(p.kfMinFrames), Double(p.kfMaxFrames), p.kfInlierRatio, Double(p.kfMinInliers), p.kfRotThreshDeg,
     p.kfTransThresh, Double(p.localMapTopK), Double(p.localMapNeighborK), p.localMapRadius]
  }

  private func coefficients(_ m: Matx44d) -> [Double] {
    [m.v0, m.v1, m.v2, m.v3, m.v4, m.v5, m.v6, m.v7, m.v8, m.v9, m.v10, m.v11, m.v12, m.v13, m.v14, m.v15]
  }

  private func makeTracker(_ camera: Mat, params: CV.slam.OdometryParams? = nil) throws -> CV.slam.VisualOdometry {
    let detector = try ORB.create(nfeatures: 200, nlevels: 1, edgeThreshold: 16, patchSize: 15, fastThreshold: 12)
    let matcher = try BFMatcher.create(normType: .hamming, crossCheck: true)
    return try CV.slam.VisualOdometry.create(detector, matcher: matcher, cameraMatrix: camera, params: params)
  }

  @Test func bootstrapTrajectoryAndReset() throws {
    try CV.setRNGSeed(330)
    var params = try CV.slam.OdometryParams()
    try expectNumbers(parameters(params), "ptcloud/slamDefaults")
    params.minInitInliers = 12
    params.minInitParallaxDeg = 0.2
    params.minInitPoints = 10
    params.hfRatioThresh = 0.99
    params.essentialRansacThresh = 0.4
    let tracking = try makeTracker(fixture("Generated/ptcloud/slamCamera"), params: params)
    try expectNumbers(parameters(tracking.getParams()), "ptcloud/slamInitial")
    params.pnpRansacIters = 250
    params.pnpReprojThresh = 2.5
    params.motionModelRadius = 9
    params.kfMaxFrames = 20
    params.localMapNeighborK = 3
    try tracking.setParams(params)
    try expectNumbers(parameters(tracking.getParams()), "ptcloud/slamUpdated")

    var states = [Int](), poses = [Matx44d]()
    func snapshot() throws {
      let path = try tracking.getTrajectory()
      states += try [tracking.getState().rawValue, tracking.getNumKeyframes(), tracking.getNumMapPoints(), path.count]
      poses.append(try tracking.getLastPose())
      poses += path
    }
    try snapshot()
    let a = try tracking.processFrame(fixture("Generated/ptcloud/slamFirst"))
    try snapshot()
    let b = try tracking.processFrame(fixture("Generated/ptcloud/slamSecond"))
    try snapshot()
    try tracking.reset()
    try snapshot()
    try expectNumbers([a ? 1 : 0, b ? 1 : 0], "ptcloud/slamProcessed")
    try expectNumbers(states.map(Double.init), "ptcloud/slamStates")
    // The essential-matrix fit and the median-depth scale use Float feature coordinates.
    try expectNumbers(poses.flatMap(coefficients), "ptcloud/slamPoses", tolerance: 1e-6)
  }

  @Test func rejectsInvalidIntrinsics() throws {
    #expect(throws: OpenCVError.self) { try makeTracker(Mat(rows: 2, cols: 2, depth: .float64)) }
  }

  @Test func releasesTrackingObjectsSettingsAndNestedResults() throws {
    try expectNoLeaks {
      for _ in 0..<16 {
        let tracker = try makeTracker(fixture("Generated/ptcloud/slamCamera"))
        _ = try tracker.processFrame(fixture("Generated/ptcloud/slamFirst"))
        _ = try tracker.getTrajectory()
        let settings = try OdometrySettings()
        try settings.setIterCounts([4, 2])
        _ = try settings.getIterCounts()
        let odometry = try Odometry(otype: .depth, settings: settings, algtype: .common)
        try odometry.prepareFrame(OdometryFrame(depth: fixture("Generated/ptcloud/trackingDepth")))
        _ = try odometry.getNormalsComputer()?.getK()
        let tree = try Octree.createWithResolution(0.25, pointCloud: fixture("Generated/ptcloud/points"),
                                                   colors: fixture("Generated/ptcloud/colors"))
        _ = try tree.radiusNNSearchWithColors(Point3f(), radius: 2)
        _ = try TriangleRasterizeSettings().setShadingType(.flat)
        let model = try RgbdNormals.create(8, cols: 10, depth: .float32, K: fixture("Generated/ptcloud/depthK"),
                                           method: .crossProduct)
        _ = try model.apply(fixture("Generated/ptcloud/dense"))
      }
    }
  }
}
