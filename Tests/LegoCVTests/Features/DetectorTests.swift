import Foundation
import LegoCV
import Testing

func matchValues(_ matches: [DMatch]) -> [Double] {
  matches.flatMap { [Double($0.queryIdx), Double($0.trainIdx), Double($0.imgIdx), Double($0.distance)] }
}

func expectFeatures(_ points: [KeyPoint], _ descriptors: Mat, norm: NormTypes, name: String,
                    descriptorTolerance: Tolerance = .exact, sourceLocation: SourceLocation = #_sourceLocation) throws {
  try #require(!points.isEmpty && descriptors.rows == points.count, sourceLocation: sourceLocation)
  let order = points.indices.sorted {
    let a = points[$0], b = points[$1]
    return (a.classId, a.octave, a.pt.y, a.pt.x, a.angle, a.size) <
           (b.classId, b.octave, b.pt.y, b.pt.x, b.angle, b.size)
  }
  var keys = [Double]()
  for index in order {
    let p = points[index]
    keys += [Double(p.pt.x), Double(p.pt.y), Double(p.size), Double(p.angle), Double(p.response),
             Double(p.octave), Double(p.classId)]
  }
  // Float orientation differs by up to one unit in its last place at 360 degrees.
  // Position and response use the same precision. Integer fields must agree exactly.
  try expectNumbers(keys, "features/\(name)Keys", tolerance: 5e-5, sourceLocation: sourceLocation)
  let rows = try order.map { try descriptors.region(rows: $0..<($0 + 1), cols: 0..<descriptors.cols) }
  let sorted = try CV.vconcat(rows)
  try expect(sorted, matches: "features/" + name, descriptorTolerance, sourceLocation: sourceLocation)
  let matches = try BFMatcher(normType: norm).match(sorted, trainDescriptors: CV.flip(sorted, flipCode: 0))
  try expectNumbers(matchValues(matches), "features/\(name)Matches", sourceLocation: sourceLocation)
}

@Suite(.checksKeptArguments) struct DetectorTests {
  private func detect(_ detector: Feature2D, _ name: String, mask: Mat, image: Mat) throws {
    let result = try detector.detectAndCompute(image, mask: mask)
    try expectFeatures(result.keypoints, result.descriptors, norm: detector.defaultNorm(), name: name)
  }

  private func detectOnly(_ detector: Feature2D, _ name: String, mask: Mat, image: Mat) throws {
    var keys = try detector.detect(image, mask: mask)
    // FAST, MSER, GFTT and blob detection do not compute descriptors themselves.
    let orb = try ORB.create(nfeatures: 100, nlevels: 1, edgeThreshold: 16)
    let descriptors = try orb.compute(image, keypoints: &keys)
    try expectFeatures(keys, descriptors, norm: orb.defaultNorm(), name: name)
  }

  private func configuredORB() throws -> ORB {
    let orb = try ORB.create(nfeatures: 37, scaleFactor: 1.25, nlevels: 4, edgeThreshold: 17,
                             firstLevel: 1, wTAK: 3, scoreType: .fastScore, patchSize: 25, fastThreshold: 16)
    try orbSettings(orb, "orbFactory")
    try orb.setMaxFeatures(21)
    try orb.setScaleFactor(1.375)
    try orb.setNLevels(1)
    try orb.setEdgeThreshold(19)
    try orb.setFirstLevel(0)
    try orb.setWTA_K(4)
    try orb.setScoreType(.harrisScore)
    try orb.setPatchSize(31)
    try orb.setFastThreshold(15)
    try orbSettings(orb, "orbSettings")
    return orb
  }

  private func orbSettings(_ p: ORB, _ name: String) throws {
    let settings = try [Double(p.getMaxFeatures()), p.getScaleFactor(), Double(p.getNLevels()),
                        Double(p.getEdgeThreshold()), Double(p.getFirstLevel()), Double(p.getWTA_K()),
                        Double(p.getScoreType().rawValue), Double(p.getPatchSize()), Double(p.getFastThreshold())]
    let descriptor = try [Double(p.descriptorSize()), p.descriptorType() == .uint8 ? 1.0 : 0, Double(p.defaultNorm().rawValue)]
    try expectNumbers(settings + descriptor, "features/" + name)
  }

  @Test func orbDetectionAndBatchDescription() throws {
    let image = try fixture("input/corners"), mask = try fixture("features/mask"), orb = try configuredORB()
    try detect(orb, "orbMasked", mask: mask, image: image)
    let images = [image, image]
    var points = try orb.detect(images, masks: [mask, Mat()])
    let descriptors = try orb.compute(images, keypoints: &points)
    try #require(descriptors.count == 2 && points.count == 2)
    for i in 0..<2 {
      try expectFeatures(points[i], descriptors[i], norm: orb.defaultNorm(), name: "batch\(i)")
    }
    #expect(throws: OpenCVError.self) { try orb.detect(images, masks: [mask]) }
    #expect(throws: OpenCVError.self) { try orb.setFirstLevel(-1) }
  }

  @Test func saveAndReloadDetectorSettings() throws {
    let orb = try configuredORB()
    try withMediaDirectory { directory in
      let path = directory.appendingPathComponent("detector.yml").path
      try orb.write(path)
      let restored = try ORB.create()
      try restored.read(path)
      try orbSettings(restored, "orbRestored")
    }
    let storage = try FileStorage(filename: "features.yml", flags: [.write, .memory])
    try orb.write(storage, name: "detector")
    let archive = try storage.releaseAndGetString()
    #expect(try archive == referenceString("features/orbArchive"))
  }

  @Test func siftWithFloatAndByteDescriptors() throws {
    func settings(_ p: SIFT, _ name: String) throws {
      let settings = try [Double(p.getNFeatures()), Double(p.getNOctaveLayers()), p.getContrastThreshold(),
                          p.getEdgeThreshold(), p.getSigma(), Double(p.descriptorSize()),
                          p.descriptorType() == .uint8 ? 1.0 : 0, Double(p.defaultNorm().rawValue)]
      try expectNumbers(settings, "features/" + name)
    }
    let image = try fixture("input/corners")
    let sift = try SIFT.create(nfeatures: 23, nOctaveLayers: 4, contrastThreshold: 0.045,
                               edgeThreshold: 8.5, sigma: 1.35, enablePreciseUpscale: true)
    try settings(sift, "siftFactory")
    try sift.setNFeatures(16)
    try sift.setNOctaveLayers(3)
    try sift.setContrastThreshold(0.025)
    try sift.setEdgeThreshold(9.25)
    try sift.setSigma(1.5)
    try settings(sift, "siftSettings")
    try detect(sift, "sift", mask: fixture("features/mask"), image: image)
    let bytes = try SIFT.create(14, nOctaveLayers: 3, contrastThreshold: 0.04, edgeThreshold: 10,
                                sigma: 1.6, descriptorType: .uint8)
    try settings(bytes, "siftBytes")
    try detect(bytes, "byteDescriptors", mask: Mat(), image: image)
    #expect(throws: OpenCVError.self) {
      try SIFT.create(14, nOctaveLayers: 3, contrastThreshold: 0.04, edgeThreshold: 10, sigma: 1.6, descriptorType: .int32)
    }
  }

  @Test func affineViewsAndDescriptors() throws {
    let affine = try AffineFeature.create(configuredORB(), maxTilt: 1, minTilt: 0, tiltStep: 1.5, rotateStepBase: 90)
    let initial = try affine.getViewParams()
    try affine.setViewParams([1, 1], rolls: [0, 90])
    let actual = try affine.getViewParams()
    try expectNumbers((initial.tilts + initial.rolls + actual.tilts + actual.rolls).map(Double.init), "features/views")
    try detect(affine, "affine", mask: fixture("features/mask"), image: fixture("input/corners"))
    #expect(throws: OpenCVError.self) { try affine.setViewParams([1], rolls: [0, 20]) }
  }

  @Test func fastAndGoodFeatures() throws {
    let image = try fixture("input/corners"), mask = try fixture("features/mask")
    let fast = try FastFeatureDetector.create(threshold: 33, nonmaxSuppression: false, type: .type7_12)
    func fastSettings() throws -> [Double] {
      try [Double(fast.getThreshold()), fast.getNonmaxSuppression() ? 1 : 0, Double(fast.getType().rawValue)]
    }
    let before = try fastSettings()
    try fast.setThreshold(28)
    try fast.setNonmaxSuppression(true)
    try fast.setType(.type9_16)
    try expectNumbers(before + fastSettings(), "features/fastSettings")
    try detectOnly(fast, "fast", mask: mask, image: image)
    func settings(_ p: GFTTDetector, _ name: String) throws {
      try expectNumbers([Double(p.getMaxFeatures()), p.getQualityLevel(), p.getMinDistance(),
                         Double(p.getBlockSize()), Double(p.getGradientSize()), p.getHarrisDetector() ? 1 : 0, p.getK()],
                        "features/" + name)
    }
    let gftt = try GFTTDetector.create(maxCorners: 18, qualityLevel: 0.12, minDistance: 4.5, blockSize: 3,
                                       useHarrisDetector: true, k: 0.065)
    try settings(gftt, "gfttFactory")
    try gftt.setMaxFeatures(12)
    try gftt.setQualityLevel(0.08)
    try gftt.setMinDistance(9.5)
    try gftt.setBlockSize(5)
    try gftt.setGradientSize(3)
    try gftt.setHarrisDetector(false)
    try gftt.setK(0.035)
    try settings(gftt, "gfttSettings")
    try detectOnly(gftt, "gftt", mask: mask, image: image)
    let gradient = try GFTTDetector.create(19, qualityLevel: 0.15, minDistance: 7.5, blockSize: 3,
                                           gradientSize: 5, useHarrisDetector: true, k: 0.05)
    try settings(gradient, "gradientSettings")
    try detectOnly(gradient, "gradient", mask: Mat(), image: image)
  }

  private func outlines(_ rows: [[Point]]) -> [Double] {
    rows.flatMap { row in [Double(row.count)] + row.flatMap { [Double($0.x), Double($0.y)] } }
  }

  @Test func extremalRegionsAndBoundingBoxes() throws {
    let mser = try MSER.create(delta: 7, minArea: 45, maxArea: 870, maxVariation: 0.22, minDiversity: 0.14,
                               maxEvolution: 120, areaThreshold: 1.03, minMargin: 0.012, edgeBlurSize: 3)
    func settings(_ name: String) throws {
      try expectNumbers([Double(mser.getDelta()), Double(mser.getMinArea()), Double(mser.getMaxArea()),
                         mser.getMaxVariation(), mser.getMinDiversity(), Double(mser.getMaxEvolution()),
                         mser.getAreaThreshold(), mser.getMinMargin(), Double(mser.getEdgeBlurSize()),
                         mser.getPass2Only() ? 1 : 0], "features/" + name)
    }
    try settings("regionFactory")
    try mser.setDelta(6)
    try mser.setMinArea(80)
    try mser.setMaxArea(420)
    try mser.setMaxVariation(0.35)
    try mser.setMinDiversity(0.23)
    try mser.setMaxEvolution(158)
    try mser.setAreaThreshold(1.08)
    try mser.setMinMargin(0.018)
    try mser.setEdgeBlurSize(5)
    try mser.setPass2Only(true)
    try settings("regionSettings")
    let image = try fixture("input/corners")
    let (regions, boxes) = try mser.detectRegions(image)
    try expectNumbers(boxes.flatMap { [Double($0.x), Double($0.y), Double($0.width), Double($0.height)] }, "features/boxes")
    try expectNumbers(outlines(regions), "features/regions")
    try detectOnly(mser, "mser", mask: fixture("features/mask"), image: image)
  }

  @Test func blobFiltersAndContours() throws {
    func settings(_ p: SimpleBlobDetector.Params, _ name: String) throws {
      let limits = [Double(p.thresholdStep), Double(p.minThreshold), Double(p.maxThreshold), Double(p.minRepeatability),
                    Double(p.minDistBetweenBlobs), p.filterByColor ? 1 : 0, Double(p.blobColor)]
      let area = [p.filterByArea ? 1.0 : 0, Double(p.minArea), Double(p.maxArea),
                  p.filterByCircularity ? 1 : 0, Double(p.minCircularity), Double(p.maxCircularity)]
      let shape = [p.filterByInertia ? 1.0 : 0, Double(p.minInertiaRatio), Double(p.maxInertiaRatio),
                   p.filterByConvexity ? 1 : 0, Double(p.minConvexity), Double(p.maxConvexity), p.collectContours ? 1 : 0]
      try expectNumbers(limits + area + shape, "features/" + name)
    }
    var params = try SimpleBlobDetector.Params()
    try settings(params, "blobDefaults")
    params.minArea = 75
    params.maxArea = 670
    params.filterByCircularity = true
    params.minCircularity = 0.7
    let detector = try SimpleBlobDetector.create(parameters: params)
    try settings(detector.getParams(), "blobFactory")
    params.thresholdStep = 12
    params.minThreshold = 30
    params.maxThreshold = 180
    params.minRepeatability = 4
    params.minDistBetweenBlobs = 14
    params.collectContours = true
    try detector.setParams(params)
    try settings(detector.getParams(), "blobSettings")
    try detectOnly(detector, "blobs", mask: Mat(), image: fixture("features/disks"))
    try expectNumbers(outlines(detector.getBlobContours()), "features/contours")
  }

  @Test func featureConstants() throws {
    try expectMediaEnums([ORB.ScoreType.fastScore, FastFeatureDetector.DetectorType.type9_16,
                          FastFeatureDetector.Property.fastN, DescriptorMatcher.MatcherType.sl2, ANNIndex.Distance.angular],
                         "features/enums")
  }
}
