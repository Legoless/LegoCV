import Foundation
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct StitchingFeatureTests {
  private typealias Detail = CV.detail
  private typealias Features = Detail.ImageFeatures
  private typealias Pair = Detail.MatchesInfo
  private typealias Camera = Detail.CameraParams

  @Test func valueInitializersUseOpenCVDefaults() throws {
    let camera = try Camera()
    let image = try Features()
    let pair = try Pair()
    try expect(camera.R, matches: "stitching/identity")
    try expect(camera.t, matches: "stitching/zero")
    try expect(camera.K(), matches: "stitching/identity")
    var values = [camera.focal, camera.aspect, camera.ppx, camera.ppy]
    values += [image.img_idx, image.img_size.width, image.img_size.height, image.keypoints.count,
               image.descriptors.isEmpty ? 1 : 0].map(Double.init)
    values += [pair.src_img_idx, pair.dst_img_idx, pair.matches.count, pair.inliers_mask.count,
               pair.num_inliers, pair.H.isEmpty ? 1 : 0].map(Double.init)
    try expectNumbers(values + [pair.confidence], "stitching/valueDefaults")
    let explicit = Camera(R: camera.R, t: camera.t)
    #expect(explicit.focal == camera.focal && explicit.aspect == camera.aspect)
    let empty = Pair(matches: [], inliers_mask: [], H: Mat())
    #expect(empty.src_img_idx == pair.src_img_idx && empty.dst_img_idx == pair.dst_img_idx)
  }

  private func verifyFeatures(_ image: Features, _ name: String) throws {
    let keys = try image.getKeypoints()
    #expect(keys == image.keypoints)
    try #require(!keys.isEmpty && keys.count == image.descriptors.rows)
    let order = keys.indices.sorted {
      (keys[$0].pt.y, keys[$0].pt.x) < (keys[$1].pt.y, keys[$1].pt.x)
    }
    var fields = [image.img_idx, image.img_size.width, image.img_size.height].map(Double.init)
    var rows = [Mat]()
    for i in order {
      let key = keys[i]
      fields += [key.pt.x, key.pt.y, key.size, key.angle, key.response].map(Double.init)
      fields += [Double(key.octave), Double(key.class_id)]
      rows.append(try image.descriptors.region(rows: i..<(i + 1), cols: 0..<image.descriptors.cols))
    }
    // ORB orientation uses Float atan2. Keep the corresponding descriptor bytes exact.
    try expectNumbers(fields, "stitching/" + name, tolerance: 1e-5)
    try expect(CV.vconcat(rows), matches: "stitching/" + name + "Descriptors")
  }

  @Test func descriptorsForSingleAndMultipleImagesOutliveTheDetector() throws {
    let image = try fixture("input/corners")
    let views = try [image.region(rows: 0..<160, cols: 0..<130).copy(), image.region(rows: 0..<160, cols: 70..<200).copy()]
    func detect() throws -> (Features, [Features]) {
      let orb = try ORB.create(nfeatures: 12, nlevels: 1)
      return try (Detail.computeImageFeatures(orb, image: image), Detail.computeImageFeatures(orb, images: views))
    }
    let (single, pair) = try detect()
    try verifyFeatures(single, "single")
    try #require(pair.count == 2)
    try verifyFeatures(pair[0], "left")
    try verifyFeatures(pair[1], "right")
    #expect(throws: CVError.self) { try Detail.computeImageFeatures(ORB.create(), images: views, masks: [image]) }
  }

  private func grid(_ index: Int, dx: Float, dy: Float) throws -> Features {
    var keys = [KeyPoint]()
    var descriptors = try Mat(rows: 12, cols: 12, depth: .float32)
    for i in 0..<12 {
      let x = Float(12 + 15 * (i % 4)) + dx, y = Float(9 + 14 * (i / 4)) + dy
      keys.append(try KeyPoint(x: x, y: y, size: 3, angle: -1, response: 0.5, octave: 1, class_id: i))
      try descriptors.setElement(Float(i + 1), at: [i, i])
    }
    return Features(img_idx: index, img_size: Size(width: 80, height: 60), keypoints: keys, descriptors: descriptors)
  }

  private func matrix(_ m: Mat) throws -> [Double] {
    var fields: [Double] = [Double(m.rows), Double(m.cols), m.depth == .float64 ? 1 : 0]
    if !m.isEmpty {
      try #require(m.channels == 1 && (m.depth == .float32 || m.depth == .float64))
      fields += try doubles(m)
    }
    return fields
  }

  private func verifyMatches(_ pairs: [Pair], _ name: String) throws {
    var fields = [Double(pairs.count)]
    for pair in pairs {
      let matches = try pair.getMatches()
      let flags = try pair.getInliers()
      #expect(matches == pair.matches)
      #expect(flags == pair.inliers_mask)
      fields += [pair.src_img_idx, pair.dst_img_idx, pair.num_inliers].map(Double.init)
      fields += [pair.confidence, Double(matches.count), Double(flags.count)]
      for m in matches {
        fields += [Double(m.queryIdx), Double(m.trainIdx), Double(m.imgIdx), Double(m.distance)]
      }
      fields += flags.map(Double.init)
      fields += try matrix(pair.H)
    }
    // Homography fitting and inversion leave double-precision residuals on the synthetic grid.
    try expectNumbers(fields, "stitching/" + name, tolerance: 1e-12)
  }

  @Test func pairwiseMatchingAndConnectedComponent() throws {
    let a = try grid(0, dx: 0, dy: 0), b = try grid(2, dx: -5, dy: 2)
    var images = try [a, grid(1, dx: 2, dy: 5), b]
    let ordinary = try Detail.BestOf2NearestMatcher(match_conf: 0.4, num_matches_thresh1: 5, num_matches_thresh2: 7)
    let factory = try Detail.BestOf2NearestMatcher.create()
    let range = try Detail.BestOf2NearestRangeMatcher(range_width: 1)
    let affine = try Detail.AffineBestOf2NearestMatcher(full_affine: true)
    try withMediaDirectory { directory throws in
      let file = directory.appendingPathComponent("unit.onnx")
      try Data(fixture("stitching/network").elements(as: UInt8.self)).write(to: file)
      let neural = try Detail.LightGlueFeaturesMatcher(lgMatcher: LightGlueMatcher.create(file.path))
      let matchers: [Detail.FeaturesMatcher] = [ordinary, factory, range, affine, neural]
      try expectNumbers(matchers.map { try $0.isThreadSafe() ? 1 : 0 }, "stitching/matcherThreads")
      let blank = Features(img_idx: 9, img_size: Size(), keypoints: [], descriptors: Mat())
      let empty = Pair(matches: [], inliers_mask: [], H: Mat())
      try CV.setRNGSeed(731)
      try verifyMatches([ordinary.apply(a, b), affine.apply(a, b), neural.apply(a, blank), empty], "matched")

      var query = a, train = b
      query.keypoints = Array(a.keypoints.prefix(3))
      train.keypoints = Array(b.keypoints.prefix(3))
      query.descriptors = try Mat(rows: 3, cols: 2, elements: [Float(0), 2, 1, 1, 2, 0])
      train.descriptors = try Mat(rows: 3, cols: 2, elements: [Float(0.875), 0, 0.25, 0, 0.625, 0])
      let filtered = try [Float(0), 0.6, 0.8].map { threshold in
        try neural.setScoreThreshold(threshold)
        return try neural.apply(query, train)
      }
      try verifyMatches(filtered, "filtered")
    }
    var mask = try Mat(rows: 3, cols: 3)
    try mask.setElement(UInt8(255), at: [0, 2])
    var pairs = try factory.apply(images, mask: mask)
    let saved = pairs
    try verifyMatches(pairs, "pairs")
    let graph = try Detail.matchesGraphAsString(["left.png", "outlier.png", "right.png"],
                                                pairwise_matches: pairs, conf_threshold: 0.5)
    #expect(try graph == referenceString("stitching/graph"))
    try verifyMatches(range.apply(images), "range")
    let indices = try Detail.leaveBiggestComponent(&images, pairwise_matches: &pairs, conf_threshold: 0.5)
    try expectNumbers(indices.map(Double.init), "stitching/indices")
    try #require(images.count == 2)
    try verifyFeatures(images[0], "grid0")
    try verifyFeatures(images[1], "grid2")
    #expect(address(images[0].descriptors) != address(a.descriptors))
    try verifyMatches(pairs, "component")
    try verifyMatches(saved, "pairs")
    try verifyEstimators(images, pairs)
    try ordinary.collectGarbage()
    let invalid = try Mat(rows: 1, cols: 2)
    #expect(throws: CVError.self) { try factory.apply(images, mask: invalid) }
    var incomplete = a
    incomplete.keypoints.removeLast()
    #expect(throws: CVError.self) { try factory.apply(incomplete, b) }
    #expect(throws: CVError.self) { try factory.apply([a, incomplete]) }
  }

  private func verifyEstimators(_ features: [Features], _ pairs: [Pair]) throws {
    func estimate(_ estimator: Detail.Estimator, _ name: String, _ input: [Camera], tolerance: Double) throws {
      var cameras = input
      let ok = try estimator.apply(features, pairwise_matches: pairs, cameras: &cameras)
      var fields: [Double] = [ok ? 1 : 0, Double(cameras.count)]
      for camera in cameras {
        fields += [camera.focal, camera.aspect, camera.ppx, camera.ppy]
        fields += try matrix(camera.R)
        fields += try matrix(camera.t)
      }
      try expectNumbers(fields, "stitching/" + name, tolerance: tolerance)
    }
    func initial(_ depth: Mat.Depth) throws -> [Camera] {
      var r = try Mat(rows: 3, cols: 3, depth: depth)
      try CV.setIdentity(&r)
      let t = try Mat(rows: 3, cols: 1, depth: .float64)
      return [Camera](repeating: Camera(focal: 80, ppx: 40, ppy: 30, R: r, t: t), count: 2)
    }
    let homography = try Detail.HomographyBasedEstimator(is_focals_estimated: true)
    var missing: [Camera] = []
    #expect(throws: CVError.self) { try homography.apply(features, pairwise_matches: pairs, cameras: &missing) }
    // The initial transforms are computed by matrix inversion in Double.
    try estimate(homography, "homographyCameras", initial(.float64), tolerance: 1e-12)
    try estimate(Detail.AffineBasedEstimator(), "affineCameras", [], tolerance: 1e-12)

    let cameras = try initial(.float32)
    let mask = try fixture("stitching/refine")
    let stop = TermCriteria(type: [.count, .eps], maxCount: 3, epsilon: 1e-6)
    // The affine adjusters return Float transforms. Ray and reprojection adjustment
    // also refine focal lengths with numerical Jacobians and platform-specific SVD.
    let adjusters: [(Detail.BundleAdjusterBase, String, Double)] = try [
      (Detail.NoBundleAdjuster(), "noAdjustment", 0),
      (Detail.BundleAdjusterAffine(), "adjustAffine", 5e-7),
      (Detail.BundleAdjusterAffinePartial(), "adjustPartial", 5e-7),
      (Detail.BundleAdjusterReproj(), "adjustReproj", 2e-4),
      (Detail.BundleAdjusterRay(), "adjustRay", 1e-4)
    ]
    for (adjuster, name, tolerance) in adjusters {
      try adjuster.setRefinementMask(mask)
      try adjuster.setConfThresh(0.5)
      try adjuster.setTermCriteria(stop)
      try expect(adjuster.refinementMask(), matches: "stitching/refine")
      #expect(try adjuster.confThresh() == 0.5)
      #expect(try adjuster.termCriteria() == stop)
      try estimate(adjuster, name, cameras, tolerance: tolerance)
    }
    #expect(throws: CVError.self) { try adjusters[0].0.setRefinementMask(cameras[0].R) }
    let adjuster = try Detail.BundleAdjusterAffine()
    try adjuster.setConfThresh(0.5)
    func reject(_ invalid: [Pair]) {
      var input = cameras
      #expect(throws: CVError.self) { try adjuster.apply(features, pairwise_matches: invalid, cameras: &input) }
    }
    var invalid = pairs
    invalid[1].inliers_mask.removeLast()
    reject(invalid)
    invalid = pairs
    invalid[1].matches[0].trainIdx = -1
    reject(invalid)
    invalid = pairs
    invalid[1].num_inliers -= 1
    reject(invalid)
  }

  @Test func nestedFeaturesReleaseDescriptorsAndKeypoints() throws {
    let source = try fixture("input/corners")
    try expectNoLeaks {
      for _ in 0..<16 {
        let orb = try ORB.create(nfeatures: 12, nlevels: 1)
        let pair = try Detail.computeImageFeatures(orb, images: [source, source])
        try #require(pair.count == 2)
        #expect(address(pair[0].descriptors) != address(pair[1].descriptors))
        #expect(try pair[0].getKeypoints() == pair[1].keypoints)
      }
    }
  }
}
