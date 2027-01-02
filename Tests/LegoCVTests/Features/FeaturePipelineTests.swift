import LegoCV
import Testing

@Suite(.checksKeptArguments) struct FeaturePipelineTests {
  @Test func anEmptySuppliedSetDoesNotRedetectKeypoints() throws {
    let image = try fixture("input/corners")
    let orb = try ORB.create(nfeatures: 20, nlevels: 1)
    let fresh = try orb.detectAndCompute(image, mask: Mat())
    let empty = try orb.detectAndCompute(image, mask: Mat(), useProvidedKeypoints: true)
    try expectNumbers([Double(fresh.keypoints.count), Double(fresh.descriptors.rows), Double(empty.keypoints.count),
                       empty.descriptors.isEmpty ? 1 : 0], "features/provided")
    // compute supplies a nonempty list to the same ORB descriptor path.
    var supplied = try [KeyPoint(x: 60, y: 53, size: 31, angle: 45), KeyPoint(x: 124, y: 99, size: 31, angle: 120)]
    try expect(orb.compute(image, keypoints: &supplied), matches: "features/supplied")
  }

  @Test func matchedKeypointsEstimateTheCropOffset() throws {
    let source = try fixture("input/corners")
    let left = try source.region(rows: 0..<148, cols: 0..<184)
    let right = try source.region(rows: 7..<155, cols: 11..<195)
    let detector = try ORB.create(nfeatures: 100, nlevels: 1, edgeThreshold: 21)
    let a = try detector.detectAndCompute(left, mask: Mat())
    var descriptors = Mat()
    let b = try detector.detectAndCompute(right, mask: Mat(), into: &descriptors)
    let matcher = try BFMatcher(normType: detector.defaultNorm(), crossCheck: true)
    let matches = try matcher.match(a.descriptors, trainDescriptors: descriptors).filter { $0.distance == 0 }
    try #require(matches.count >= 8)
    let from = try KeyPoint.convert(a.keypoints, keypointIndexes: matches.map(\.queryIdx))
    let to = try KeyPoint.convert(b, keypointIndexes: matches.map(\.trainIdx))
    // The points have integer coordinates. The two consensus solvers use
    // different SVD and Float kernels to recover the same translation.
    let fit = Tolerance(maximum: 2e-6, share: 1)
    let result = try CV.findHomography(from, dstPoints: to, method: .ransac, ransacReprojThreshold: 0.25,
                                       maxIters: 180, confidence: 0.98)
    try expect(result.result, matches: "features/map", fit)
    try expect(result.mask, matches: "features/inliers")
    var params = try UsacParams()
    params.threshold = 0.375
    params.randomGeneratorState = 65
    let robust = try CV.findHomography(from, dstPoints: to, params: params)
    try expect(robust.result, matches: "features/usacMap", fit)
    try expect(robust.mask, matches: "features/usacInliers")
    var output = result.mask, mask = result.result
    try CV.findHomography(from, dstPoints: to, params: params, into: &output, mask: &mask)
    try expect(output, matches: "features/usacMap", fit)
    try expect(mask, matches: "features/usacInliers")
    var corrupted = to
    corrupted[0] = Point2f(x: 600, y: -200)
    let rejected = try CV.findHomography(from, dstPoints: corrupted, method: .ransac, ransacReprojThreshold: 0.25,
                                         maxIters: 180, confidence: 0.98)
    try expect(rejected.result, matches: "features/robustMap", fit)
    try expect(rejected.mask, matches: "features/robustInliers")
    #expect(throws: OpenCVError.self) { try KeyPoint.convert(b, keypointIndexes: [b.count]) }
  }

  @Test func cornerRankingAndSubpixelRefinement() throws {
    let image = try fixture("input/corners"), mask = try fixture("features/mask")
    var points = try CV.goodFeaturesToTrack(image, maxCorners: 15, qualityLevel: 0.04, minDistance: 9)
    try expect(points, matches: "features/minEigen")
    let original = points
    let criteria = TermCriteria(type: [.count, .eps], maxCount: 15, epsilon: 0.01)
    try CV.cornerSubPix(image, corners: &points, winSize: Size(width: 3, height: 5),
                        zeroZone: Size(width: -1, height: -1), criteria: criteria)
    // Each iteration interpolates a Float patch and solves for its center.
    try expect(points, matches: "features/refined", Tolerance(maximum: 2e-4, share: 1))
    try expect(original, matches: "features/minEigen")
    let harris = try CV.goodFeaturesToTrack(image, maxCorners: 11, qualityLevel: 0.05, minDistance: 8,
                                            mask: mask, blockSize: 5, gradientSize: 3, useHarrisDetector: true, k: 0.06)
    try expect(harris, matches: "features/harris")
    let ranked = try CV.goodFeaturesToTrackWithQuality(image, maxCorners: 9, qualityLevel: 0.02, minDistance: 7,
                                                       mask: mask, gradientSize: 5)
    try expect(ranked.corners, matches: "features/ranked")
    // SIMD can fuse multiply-add in the Float minimum eigenvalues.
    try expect(ranked.cornersQuality, matches: "features/quality", Tolerance(maximum: 2e-6, share: 1))
    #expect(throws: OpenCVError.self) {
      try CV.goodFeaturesToTrack(image, maxCorners: 15, qualityLevel: 0, minDistance: 9)
    }
  }

  @Test func drawSingleFlatAndGroupedMatches() throws {
    let image = try fixture("input/scene")
    let a = try image.region(rows: 0..<35, cols: 0..<40), b = try image.region(rows: 16..<46, cols: 22..<58)
    let p = try [KeyPoint(x: 7, y: 11, size: 6, angle: 40), KeyPoint(x: 22, y: 25, size: 9, angle: 130),
                 KeyPoint(x: 32, y: 5, size: 5, angle: 270)]
    let q = try [KeyPoint(x: 15, y: 20, size: 7, angle: 20), KeyPoint(x: 10, y: 5, size: 3),
                 KeyPoint(x: 28, y: 12, size: 4)]
    let matches = try [DMatch(queryIdx: 0, trainIdx: 1, distance: 2), DMatch(queryIdx: 1, trainIdx: 2, distance: 1),
                       DMatch(queryIdx: 2, trainIdx: 0, distance: 3)]
    let color = Scalar(23, 171, 209), single = Scalar(128, 31, 74)
    var out = Mat()
    try CV.drawKeypoints(a, keypoints: p, outImage: &out, color: color, flags: .drawRichKeypoints)
    try expect(out, matches: "features/keys")
    try CV.drawMatches(a, keypoints1: p, img2: b, keypoints2: q, matches1to2: matches, outImg: &out,
                       matchColor: color, singlePointColor: single, matchesMask: [1, 0, 1])
    try expect(out, matches: "features/matches")
    try CV.drawMatches(a, keypoints1: p, img2: b, keypoints2: q, matches1to2: matches, outImg: &out,
                       matchesThickness: 3, matchColor: single, singlePointColor: color, matchesMask: [0, 1, 1],
                       flags: .notDrawSinglePoints)
    try expect(out, matches: "features/thick")
    let pairs = [[matches[1], matches[2]], [matches[0]]]
    try CV.drawMatches(a, keypoints1: p, img2: b, keypoints2: q, matches1to2: pairs, outImg: &out,
                       matchColor: color, singlePointColor: single, matchesMask: [[1, 0], [1]])
    try expect(out, matches: "features/pairs")
    try CV.drawMatches(a, keypoints1: p, img2: b, keypoints2: q, matches1to2: [], outImg: &out,
                       matchColor: color, singlePointColor: single)
    try expect(out, matches: "features/noMatches")
    let empty = try KeyPoint.convert([])
    let points: [Point2f] = empty
    try expectNumbers([Double(points.count)], "features/empty")
  }
}
