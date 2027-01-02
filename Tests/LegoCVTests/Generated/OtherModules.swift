import Testing
@testable import LegoCV

/// Cross-module checks alongside the more extensive core and imgproc references.
@Suite(.checksKeptArguments) struct OtherModules {
  @Test func orbFactoryAndBaseMethod() throws {
    let source = try fixture("input/corners")
    let detector: Feature2D = try ORB.create(nfeatures: 60)
    let (keys, descriptors) = try detector.detectAndCompute(source, mask: nil)
    let expected = try fixture("features/ORB-keypoints")
    try #require(keys.count == expected.rows)
    try #require(descriptors.shape == [keys.count, 32])
    // Keep each descriptor with its keypoint when the backend returns a different order.
    let order = keys.indices.sorted {
      let (a, b) = (keys[$0], keys[$1])
      return (a.octave, a.pt.y, a.pt.x) < (b.octave, b.pt.y, b.pt.x)
    }
    let table = order.map { keys[$0] }.flatMap {
      [$0.pt.x, $0.pt.y, $0.size, $0.angle, $0.response, Float($0.octave), Float($0.classId)]
    }
    // Same rounding allowances as the hand-written wrapper. Float multiply-add can be fused,
    // and a small change of angle can flip a few descriptor bits.
    for (a, b) in zip(table, try expected.elements(as: Float.self)) {
      #expect(abs(a - b) <= 1e-4 * max(1, abs(b)))
    }
    let reference = try fixture("features/ORB-descriptors")
    try #require(descriptors.shape == reference.shape)
    let rows = try descriptors.elements(as: UInt8.self)
    let sorted = order.flatMap { rows[($0 * 32)..<($0 * 32 + 32)] }
    let bits = zip(sorted, try reference.elements(as: UInt8.self))
      .reduce(0) { $0 + ($1.0 ^ $1.1).nonzeroBitCount }
    #expect(Double(bits) <= 0.01 * Double(reference.elementCount * 8))
  }

  @Test func descriptorsForProvidedKeypoints() throws {
    let source = try fixture("input/corners")
    let detector: Feature2D = try ORB.create()
    // ORB discards the point too close to the edge, so the caller also gets the filtered list back.
    let initial = try [KeyPoint(x: 96, y: 80, size: 31, angle: 0, classId: 7),
                       KeyPoint(x: 5, y: 5, size: 31, angle: 0, classId: 8),
                       KeyPoint(x: 140, y: 100, size: 31, angle: 0, classId: 9)]
    var points = initial
    let descriptors = try detector.detectAndCompute(source, keypoints: &points)
    try expectNumbers(points.map { Double($0.classId) }, "providedKeypointIds")
    try expect(descriptors, matches: "Generated/providedDescriptors")
    var destination = Mat()
    var again = initial
    try detector.detectAndCompute(source, mask: nil, keypoints: &again, into: &destination)
    #expect(again == points)
    try expect(destination, matches: "Generated/providedDescriptors")
  }

  @Test func propertyHandlesAreIndependent() throws {
    let filter = try KalmanFilter(dynamParams: 2, measureParams: 1)
    var input = try Mat(rows: 2, cols: 1, elements: [Float(1), 2])
    try filter.setStatePre(input)
    let snapshot = try filter.getStatePre()
    try CV.setIdentity(&input)
    #expect(try filter.getStatePre().elements(as: Float.self) == [1, 2])
    try filter.setStatePre(input)
    #expect(try snapshot.elements(as: Float.self) == [1, 2])
    #expect(try filter.getStatePre().elements(as: Float.self) == [1, 0])
  }

  private func movingPoint() throws -> KalmanFilter {
    let filter = try KalmanFilter(dynamParams: 2, measureParams: 1)
    try filter.setTransitionMatrix(Mat(rows: 2, cols: 2, elements: [Float(1), 1, 0, 1]))
    return filter
  }

  @Test func aPredictionSurvivesTheNextPrediction() throws {
    let filter = try movingPoint()
    try filter.setStatePost(fixture("Generated/initialState"))
    let first = try filter.predict()
    let snapshot = try filter.getStatePre()
    let second = try filter.predict()
    try expect(first, matches: "Generated/firstPrediction")
    try expect(snapshot, matches: "Generated/firstPrediction")
    try expect(second, matches: "Generated/secondPrediction")
    #expect(address(first) != address(snapshot))
  }

  @Test func predictingNeverWritesThroughAPropertySetter() throws {
    let filter = try movingPoint()
    let initial = try fixture("Generated/initialState")
    try filter.setStatePost(initial)
    let before = try filter.getStatePost()
    var scratch = Mat()
    try filter.predict(into: &scratch)
    try expect(scratch, matches: "Generated/firstPrediction")
    try expect(initial, matches: "Generated/initialState")
    try expect(before, matches: "Generated/initialState")
    try expect(filter.getStatePost(), matches: "Generated/firstPrediction")
  }

  @Test func matcherRetainsReadOnlyTrainingDataAndReturnsIndependentArrays() throws {
    let matcher = try BFMatcher.create(normType: .l2)
    var training = try Mat(rows: 2, cols: 2, elements: [Float(0), 0, 3, 4])
    try matcher.add([training])
    let snapshot = try #require(matcher.getTrainDescriptors().first)
    #expect(address(snapshot) != address(training))
    try CV.setIdentity(&training)
    let query = try Mat(rows: 1, cols: 2, elements: [Float(3), 4])
    let match = try #require(matcher.match(query).first)
    try expectNumbers([Double(match.queryIdx), Double(match.trainIdx), Double(match.imgIdx), Double(match.distance)], "match")
    let stored = try #require(matcher.getTrainDescriptors().first)
    try matcher.clear()
    try expect(snapshot, matches: "Generated/trainingData")
    try expect(stored, matches: "Generated/trainingData")
  }

  @Test func namedGroupsOfAnonymousConstants() throws {
    let calibration: CalibrationFlags = [.useIntrinsicGuess, .fixFocalLength]
    let fisheye: CV.fisheye.CalibrationFlags = [.recomputeExtrinsic, .fixK4]
    let stereo = try StereoSGBM.create()
    try stereo.setMode(.hh)
    let values = try [calibration.rawValue, fisheye.rawValue, stereo.getMode().rawValue]
    try expectNumbers(values.map(Double.init), "anonymous")
    let patch = try fixture("Generated/patch")
    var mask = try Mat(rows: 8, cols: 8)
    try mask.setElement(UInt8(255), at: [3, 4])
    // Rounding in the interpolated colour of the one reconstructed pixel.
    try expect(CV.inpaint(patch, inpaintMask: mask, inpaintRadius: 2, flags: .telea),
               matches: "Generated/repaired", Tolerance(maximum: 1, share: 1.0 / 64))
  }

  @Test func codecsAndNetworkInput() throws {
    let patch = try fixture("Generated/patch")
    let png = try CV.imencode(".png", img: patch)
    try #require(png.result && !png.buf.isEmpty)
    let encoded = try Mat(rows: 1, cols: png.buf.count, elements: png.buf)
    try expect(CV.imdecode(encoded, flags: .color), matches: "Generated/decoded")
    try expect(CV.imdecode(encoded, flags: [.color, .ignoreOrientation]), matches: "Generated/decoded")
    try expect(CV.ccm.gammaCorrection(patch, gamma: 2), matches: "Generated/gamma")
    let blob = try CV.dnn.blobFromImage(patch, scalefactor: 0.5, mean: Scalar(1, 2, 3), swapRB: true)
    try expect(blob, matches: "Generated/blob")
    let images = try CV.dnn.imagesFromBlob(blob)
    try #require(images.count == 1)
    try expect(images[0], matches: "Generated/plane")
  }

  @Test func detectorGeometryAndImageRegions() throws {
    let dictionary = try CV.aruco.getPredefinedDictionary(.dict4x4_50)
    let marker = try CV.aruco.generateImageMarker(dictionary, id: 7, sidePixels: 24)
    try expect(marker, matches: "Generated/marker")
    let m = try CV.moments(marker, binaryImage: true)
    // Higher-order moment invariants combine intermediate floating point products.
    try expect(CV.HuMoments(m), matches: "Generated/hu", Tolerance(maximum: 1e-12, share: 1))
    let valid = try CV.getValidDisparityROI(Rect(x: 1, y: 2, width: 120, height: 80),
                                            Rect(x: 3, y: 4, width: 90, height: 75),
                                            minDisparity: 0, numberOfDisparities: 16, blockSize: 5)
    let bounds = try CV.detail.resultRoi([Point(x: 1, y: 2), Point(x: 5, y: 6)],
                                         sizes: [Size(width: 8, height: 9), Size(width: 4, height: 7)])
    let code = try VideoWriter.fourcc(UInt8(ascii: "M"), UInt8(ascii: "J"), c3: UInt8(ascii: "P"), c4: UInt8(ascii: "G"))
    let numbers = [valid.x, valid.y, valid.width, valid.height, bounds.x, bounds.y, bounds.width, bounds.height, code]
    try expectNumbers(numbers.map(Double.init) + [m.m00, m.m10, m.m01], "modules")
  }

  @Test func calibrationAndPointClouds() throws {
    let grid = try fixture("Generated/grid")
    let views = try [fixture("Generated/view1"), fixture("Generated/view2")]
    let camera = try CV.initCameraMatrix2D([grid, grid], imagePoints: views, imageSize: Size(width: 101, height: 81))
    // The estimated focal lengths come from least squares on single-precision input points.
    try expect(camera, matches: "Generated/camera", Tolerance(maximum: 1e-4, share: 1))
    let cloud = try Mat(rows: 4, cols: 3, elements: [Float(1), 4, -2, 3, 7, -5, 4, 2, 9, -1, 6, 8])
    let bounds = try CV.boundingBox3D(cloud)
    try expect(bounds.minBound, matches: "Generated/lower")
    try expect(bounds.maxBound, matches: "Generated/upper")
  }

  @Test func indexAndMatcherLifetimes() throws {
    try expectNoLeaks {
      for _ in 0..<32 {
        let index = try CV.flann.Index()
        try index.release()
        let matcher = try BFMatcher.create()
        try matcher.add([fixture("Generated/trainingData")])
        _ = try matcher.getTrainDescriptors()
        try matcher.clear()
      }
    }
  }
}
