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
    values += [image.imgIdx, image.imgSize.width, image.imgSize.height, image.keypoints.count,
               image.descriptors.isEmpty ? 1 : 0].map(Double.init)
    values += [pair.srcImgIdx, pair.dstImgIdx, pair.matches.count, pair.inliersMask.count,
               pair.numInliers, pair.H.isEmpty ? 1 : 0].map(Double.init)
    try expectNumbers(values + [pair.confidence], "stitching/valueDefaults")
    let explicit = Camera(R: camera.R, t: camera.t)
    #expect(explicit.focal == camera.focal && explicit.aspect == camera.aspect)
    let empty = Pair(matches: [], inliersMask: [], H: Mat())
    #expect(empty.srcImgIdx == pair.srcImgIdx && empty.dstImgIdx == pair.dstImgIdx)
  }

  private func verifyFeatures(_ image: Features, _ name: String) throws {
    let keys = try image.getKeypoints()
    #expect(keys == image.keypoints)
    try #require(!keys.isEmpty && keys.count == image.descriptors.rows)
    let order = keys.indices.sorted {
      (keys[$0].pt.y, keys[$0].pt.x) < (keys[$1].pt.y, keys[$1].pt.x)
    }
    var fields = [image.imgIdx, image.imgSize.width, image.imgSize.height].map(Double.init)
    var rows = [Mat]()
    for i in order {
      let key = keys[i]
      fields += [key.pt.x, key.pt.y, key.size, key.angle, key.response].map(Double.init)
      fields += [Double(key.octave), Double(key.classId)]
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
      return try (Detail.computeImageFeatures(orb, image: image), Detail.computeImageFeatures(orb, images: views, masks: nil))
    }
    let (single, pair) = try detect()
    try verifyFeatures(single, "single")
    try #require(pair.count == 2)
    try verifyFeatures(pair[0], "left")
    try verifyFeatures(pair[1], "right")
    var left = try Mat(rows: image.rows, cols: image.cols)
    try CV.rectangle(&left, pt1: Point(), pt2: Point(x: 89, y: image.rows - 1), color: Scalar(255), thickness: -1)
    let orb = try ORB.create(nfeatures: 12, nlevels: 1)
    try verifyFeatures(Detail.computeImageFeatures(orb, image: image, mask: left), "masked")
    #expect(throws: OpenCVError.self) { try Detail.computeImageFeatures(ORB.create(), images: views, masks: [image]) }

    // SIFT reads past a small mask, and ORB uses whatever is in memory for one of another size or type.
    let small = try Mat(rows: 10, cols: 10, elements: [UInt8](repeating: 255, count: 100))
    let float = try Mat(rows: image.rows, cols: image.cols, elements: [Float](repeating: 255, count: image.rows * image.cols))
    for finder in try [orb, SIFT.create()] as [Feature2D] {
      for mask in [small, float] {
        expectError(code: Code.assertion, containing: "mask") { _ = try Detail.computeImageFeatures(finder, image: image, mask: mask) }
      }
    }
    // ORB takes the features of deeper color images from uninitialized memory.
    let deep = try Mat(rows: image.rows, cols: image.cols, channels: 3,
                       elements: [UInt16](repeating: 90, count: image.rows * image.cols * 3))
    expectError(code: Code.assertion, containing: "CV_8U") { _ = try Detail.computeImageFeatures(orb, image: deep) }
    expectError(code: Code.assertion, containing: "CV_8U") { _ = try Detail.computeImageFeatures(orb, images: [image, deep]) }
  }

  /// Descriptors with `width` bytes. The second set differs by one bit in each row.
  private func binary(width: Int) throws -> (Features, Features) {
    var first = try grid(0, dx: 0, dy: 0), second = try grid(2, dx: -5, dy: 2)
    var codes = [UInt8](repeating: 0, count: 12 * width)
    for row in 0..<12 {
      codes[row * width + row % width] = 1 << (row % 8) | 1 << ((row + 3) % 8)
      codes[row * width + (row + 1) % width] = 1 << ((row + 5 + row / 8) % 8)
    }
    first.descriptors = try Mat(rows: 12, cols: width, elements: codes)
    for row in 0..<12 { codes[row * width + row % width] ^= 1 << ((row + 6) % 8) }
    second.descriptors = try Mat(rows: 12, cols: width, elements: codes)
    return (first, second)
  }

  /// FLANN reads 16 bytes at a time on arm64, so a shorter row ran into the next one and the last row past the end.
  @Test(arguments: [2, 20, 32, 61])
  func binaryDescriptorsOfAnyWidth(_ width: Int) throws {
    let (first, second) = try binary(width: width)
    let ordinary = try Detail.BestOf2NearestMatcher(matchConf: 0.4, numMatchesThresh1: 5, numMatchesThresh2: 7)
    let affine = try Detail.AffineBestOf2NearestMatcher(fullAffine: true, matchConf: 0.4)
    try CV.setRNGSeed(731)
    let pairs = try [ordinary.apply(first, second), affine.apply(first, second), ordinary.apply([first, second])[1]]
    try verifyMatches(pairs, "binary\(width)")
    #expect(pairs[0].matches.count == 12)
    for match in pairs[0].matches { #expect(match.distance == 1) }
  }

  @Test func anImageWithoutFeaturesHasNoMatches() throws {
    let (binary, _) = try binary(width: 32)
    let blank = Features(imgIdx: 9, imgSize: Size(width: 80, height: 60), keypoints: [], descriptors: Mat())
    let float = try grid(0, dx: 0, dy: 0)
    for matcher in try [Detail.BestOf2NearestMatcher(), Detail.AffineBestOf2NearestMatcher()] {
      for (first, second) in [(blank, blank), (binary, blank), (blank, binary), (float, blank), (blank, float)] {
        try verifyMatches([matcher.apply(first, second)], "unmatched")
      }
    }
  }

  private func grid(_ index: Int, dx: Float, dy: Float) throws -> Features {
    var keys = [KeyPoint]()
    var descriptors = try Mat(rows: 12, cols: 12, depth: .float32)
    for i in 0..<12 {
      let x = Float(12 + 15 * (i % 4)) + dx, y = Float(9 + 14 * (i / 4)) + dy
      keys.append(try KeyPoint(x: x, y: y, size: 3, angle: -1, response: 0.5, octave: 1, classId: i))
      try descriptors.setElement(Float(i + 1), at: [i, i])
    }
    return Features(imgIdx: index, imgSize: Size(width: 80, height: 60), keypoints: keys, descriptors: descriptors)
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
      #expect(flags == pair.inliersMask)
      fields += [pair.srcImgIdx, pair.dstImgIdx, pair.numInliers].map(Double.init)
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
    let ordinary = try Detail.BestOf2NearestMatcher(matchConf: 0.4, numMatchesThresh1: 5, numMatchesThresh2: 7)
    let factory = try Detail.BestOf2NearestMatcher.create()
    let range = try Detail.BestOf2NearestRangeMatcher(rangeWidth: 1)
    let affine = try Detail.AffineBestOf2NearestMatcher(fullAffine: true)
    try withMediaDirectory { directory throws in
      let file = directory.appendingPathComponent("unit.onnx")
      try Data(fixture("stitching/network").elements(as: UInt8.self)).write(to: file)
      let neural = try Detail.LightGlueFeaturesMatcher(lgMatcher: LightGlueMatcher.create(file.path))
      let matchers: [Detail.FeaturesMatcher] = [ordinary, factory, range, affine, neural]
      try expectNumbers(matchers.map { try $0.isThreadSafe() ? 1 : 0 }, "stitching/matcherThreads")
      let blank = Features(imgIdx: 9, imgSize: Size(), keypoints: [], descriptors: Mat())
      let empty = Pair(matches: [], inliersMask: [], H: Mat())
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
                                                pairwiseMatches: pairs, confThreshold: 0.5)
    #expect(try graph == referenceString("stitching/graph"))
    try verifyMatches(range.apply(images), "range")
    let indices = try Detail.leaveBiggestComponent(&images, pairwiseMatches: &pairs, confThreshold: 0.5)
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
    #expect(throws: OpenCVError.self) { try factory.apply(images, mask: invalid) }
    var incomplete = a
    incomplete.keypoints.removeLast()
    #expect(throws: OpenCVError.self) { try factory.apply(incomplete, b) }
    #expect(throws: OpenCVError.self) { try factory.apply([a, incomplete]) }
  }

  private func verifyEstimators(_ features: [Features], _ pairs: [Pair]) throws {
    func estimate(_ estimator: Detail.Estimator, _ name: String, _ input: [Camera], tolerance: Double) throws {
      var cameras = input
      let ok = try estimator.apply(features, pairwiseMatches: pairs, cameras: &cameras)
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
    let homography = try Detail.HomographyBasedEstimator(isFocalsEstimated: true)
    var missing: [Camera] = []
    #expect(throws: OpenCVError.self) { try homography.apply(features, pairwiseMatches: pairs, cameras: &missing) }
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
    #expect(throws: OpenCVError.self) { try adjusters[0].0.setRefinementMask(cameras[0].R) }
    let adjuster = try Detail.BundleAdjusterAffine()
    try adjuster.setConfThresh(0.5)
    func reject(_ invalid: [Pair]) {
      var input = cameras
      #expect(throws: OpenCVError.self) { try adjuster.apply(features, pairwiseMatches: invalid, cameras: &input) }
    }
    var invalid = pairs
    invalid[1].inliersMask.removeLast()
    reject(invalid)
    invalid = pairs
    invalid[1].matches[0].trainIdx = -1
    reject(invalid)
    invalid = pairs
    invalid[1].numInliers -= 1
    reject(invalid)

    // The affine adjusters read two rows of three numbers from the starting transforms.
    let partial = try Detail.BundleAdjusterAffinePartial()
    try partial.setConfThresh(0.5)
    for (rows, cols) in [(1, 3), (2, 2), (3, 2), (3, 4)] {
      var input = cameras
      input[1].R = try Mat(rows: rows, cols: cols, depth: .float32)
      for adjuster in [adjuster, partial] {
        expectError(code: Code.assertion, containing: "R.cols == 3") {
          _ = try adjuster.apply(features, pairwiseMatches: pairs, cameras: &input)
        }
      }
    }
    var wide = pairs
    for i in wide.indices where !wide[i].H.isEmpty { wide[i].H = try Mat(rows: 3, cols: 4, depth: .float64) }
    var estimated: [Camera] = []
    expectError(code: Code.assertion, containing: "H.size()") {
      _ = try Detail.AffineBasedEstimator().apply(features, pairwiseMatches: wide, cameras: &estimated)
    }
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
