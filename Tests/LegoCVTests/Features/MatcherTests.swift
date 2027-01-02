import Foundation
import LegoCV
import Testing

@Suite(.checksKeptArguments) struct MatcherTests {
  private func query() throws -> Mat {
    try Mat(rows: 3, cols: 3, elements: [Float(2), 1, 0, 5, 6, 3, 1, 3, 8])
  }

  private func training() throws -> Mat {
    try Mat(rows: 5, cols: 3, elements: [Float(3), 2, 1, 8, 6, 2, 1, 5, 9, 0, 0, 1, 4, 4, 3])
  }

  private func verify(_ groups: [[DMatch]], _ name: String, tolerance: Double = 0,
                      sourceLocation: SourceLocation = #_sourceLocation) throws {
    let values = [Double(groups.count)] + groups.flatMap { [Double($0.count)] + matchValues($0) }
    try expectNumbers(values, "matches/" + name, tolerance: tolerance, sourceLocation: sourceLocation)
  }

  private func compare(_ matcher: DescriptorMatcher, _ name: String) throws {
    let train = try training(), query = try query()
    // The mask excludes the closest match for query 0 and all matches for query 1.
    // OpenCV applies it for brute force and ignores it for FLANN.
    let mask = try Mat(rows: 3, cols: 5, elements: [UInt8(0), 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0])
    try verify([matcher.match(query, trainDescriptors: train, mask: mask)], name + "Direct")
    try verify(matcher.knnMatch(query, trainDescriptors: train, k: 2, mask: mask), name + "Knn")
    try verify(matcher.knnMatch(query, trainDescriptors: train, k: 2, mask: mask, compactResult: true), name + "Compact")
    try verify(matcher.radiusMatch(query, trainDescriptors: train, maxDistance: 4.75, mask: mask,
                                   compactResult: true), name + "Radius")
    var first = try train.region(rows: 0..<2, cols: 0..<3)
    let second = try train.region(rows: 2..<5, cols: 0..<3)
    let masks = try [mask.region(rows: 0..<3, cols: 0..<2).copy(), mask.region(rows: 0..<3, cols: 2..<5).copy()]
    try matcher.add([first, second])
    try CV.setIdentity(&first)
    try matcher.train()
    let stored = try matcher.getTrainDescriptors()
    try #require(stored.count == 2)
    try expect(stored[0], matches: "matches/\(name)First")
    try expect(stored[1], matches: "matches/\(name)Second")
    try verify([matcher.match(query, masks: masks)], name + "Stored")
    try verify(matcher.knnMatch(query, k: 2, masks: masks, compactResult: true), name + "StoredKnn")
    try verify(matcher.radiusMatch(query, maxDistance: 4.75, masks: masks), name + "StoredRadius")
    let state = try [matcher.isMaskSupported(), matcher.empty(), matcher.clone(emptyTrainData: true).empty()]
    try expectNumbers(state.map { $0 ? 1 : 0 }, "matches/\(name)State")
  }

  @Test func crossCheckDropsTheNonreciprocalMatch() throws {
    let ask = try Mat(rows: 3, cols: 2, elements: [Float(0), 0, 1, 1, 8, 4])
    let train = try Mat(rows: 3, cols: 2, elements: [Float(0), 0, 8, 3, 12, 7])
    let all = try BFMatcher(normType: .l1).match(ask, trainDescriptors: train)
    let mutual = try BFMatcher(normType: .l1, crossCheck: true).match(ask, trainDescriptors: train)
    try verify([all, mutual], "crossCheck")
  }

  @Test func bruteForceWithMasksAndTrainingData() throws {
    let matcher = try BFMatcher.create(normType: .l2)
    try compare(matcher, "bf")
    let copy = try matcher.clone()
    try matcher.clear()
    #expect(try matcher.empty())
    try verify([copy.match(query())], "clone")
    #expect(throws: OpenCVError.self) { try copy.match(query(), masks: [training()]) }
    #expect(throws: OpenCVError.self) { try copy.knnMatch(query(), k: 0) }
    #expect(throws: OpenCVError.self) { try copy.radiusMatch(query(), maxDistance: -1) }
  }

  @Test func flannTrainingAndSerialization() throws {
    let matcher = try FlannBasedMatcher(indexParams: CV.flann.LinearIndexParams(),
                                        searchParams: CV.flann.SearchParams(checks: 13, eps: 0.125))
    try compare(matcher, "flann")
    #expect(throws: OpenCVError.self) { try matcher.clone() }
    try withMediaDirectory { directory in
      let path = directory.appendingPathComponent("matcher.yml").path
      try matcher.write(path)
      let restored = try FlannBasedMatcher.create()
      try restored.read(path)
      try verify([restored.match(query(), trainDescriptors: training())], "restored")
      let storage = try FileStorage(filename: "features.yml", flags: [.write, .memory])
      try restored.write(storage, name: "matcher")
      let text = try storage.releaseAndGetString()
      #expect(try text == referenceString("matches/archive"))
    }
  }

  @Test func namedAndTypedFactories() throws {
    let ask = try fixture("matches/ask"), bits = try fixture("matches/bits")
    var groups = [[DMatch]]()
    for type: DescriptorMatcher.MatcherType in [.bruteforce, .l1, .sl2, .flannbased] {
      groups.append(try DescriptorMatcher.create(type).match(query(), trainDescriptors: training()))
    }
    for type: DescriptorMatcher.MatcherType in [.hamming, .hamminglut] {
      groups.append(try DescriptorMatcher.create(type).match(ask, trainDescriptors: bits))
    }
    groups.append(try DescriptorMatcher.create("BruteForce-Hamming(2)").match(ask, trainDescriptors: bits))
    try verify(groups, "factories")
    #expect(throws: OpenCVError.self) { try DescriptorMatcher.create("unknown") }
  }

  @Test func lightGluePairContextAndThresholds() throws {
    let bytes = try fixture("stitching/network").elements(as: UInt8.self)
    let query = try Mat(rows: 3, cols: 2, elements: [Float(0), 2, 1, 1, 2, 0])
    let train = try Mat(rows: 3, cols: 2, elements: [Float(0.875), 0, 0.25, 0, 0.625, 0])
    let qk = try Mat(rows: 3, cols: 2, elements: [Float(9), 21, 17, 8, 31, 25])
    let tk = try Mat(rows: 3, cols: 2, elements: [Float(11), 3, 15, 25, 27, 8])
    let left = Size(width: 42, height: 33), right = Size(width: 36, height: 27)
    let a = try [KeyPoint(x: 9, y: 21, size: 2), KeyPoint(x: 17, y: 8, size: 4), KeyPoint(x: 31, y: 25, size: 3)]
    let b = try [KeyPoint(x: 11, y: 3, size: 5), KeyPoint(x: 15, y: 25, size: 3), KeyPoint(x: 27, y: 8, size: 3)]
    let matcher = try LightGlueMatcher.create(bytes, scoreThreshold: 0.6)
    let initial = try matcher.getKeypointNormalization()
    try matcher.setKeypointNormalization(.maxSide)
    let actual = try matcher.getKeypointNormalization()
    let kinds = [LightGlueType.aliked, .disk]
    let states = try [Double(initial.rawValue), matcher.isMaskSupported() ? 1.0 : 0, Double(actual.rawValue)]
    try expectNumbers(states + kinds.map { Double($0.rawValue) }, "matches/normalization")
    for kind in kinds { #expect(LightGlueType(rawValue: kind.rawValue) == kind) }
    try matcher.setPairInfo(qk, trainKpts: tk, queryImageSize: left, trainImageSize: right)
    try verify([matcher.match(query, trainDescriptors: train)], "neural")
    try matcher.clearPairInfo()
    #expect(throws: OpenCVError.self) { try matcher.match(query, trainDescriptors: train) }
    #expect(throws: OpenCVError.self) { try matcher.knnMatch(query, trainDescriptors: train, k: 2) }
    #expect(throws: OpenCVError.self) { try matcher.radiusMatch(query, trainDescriptors: train, maxDistance: 1) }
    try withMediaDirectory { directory in
      let url = directory.appendingPathComponent("model.onnx")
      try Data(bytes).write(to: url)
      let file = try LightGlueMatcher.create(url.path, scoreThreshold: 0.8)
      try file.setImagePairInfo(a, trainKpts: b, queryImageSize: left, trainImageSize: right)
      try file.add([train])
      try verify(file.knnMatch(query, k: 1), "neuralStored")
      #expect(throws: OpenCVError.self) { try file.match(query) }
    }
    let disk = try LightGlueMatcher.create(fixture("matches/diskPairs").elements(as: UInt8.self),
                                            scoreThreshold: 0.25, type: .disk)
    let labels = try Mat(rows: 3, cols: 2, elements: [Float(0), 2, 0, 1, 0, 0])
    try disk.setImagePairInfo(a, trainKpts: b, queryImageSize: left, trainImageSize: right)
    // The graph uses the normalized points as scores. A fused Float scale and
    // offset can change the last bit, but also check which matches survive.
    try verify([disk.match(labels, trainDescriptors: train)], "disk", tolerance: 2e-7)
    try disk.setKeypointNormalization(.maxSide)
    try disk.setPairInfo(qk, trainKpts: tk, queryImageSize: left, trainImageSize: right)
    try verify([disk.match(labels, trainDescriptors: train)], "maxSide", tolerance: 2e-7)
  }

  @Test func searchBudgetChangesWhichNeighborsAreWritten() throws {
    let tree = try ANNIndex.create(2)
    try tree.setSeed(94)
    try tree.addItems(fixture("Generated/flann/searchData"))
    try tree.build(trees: 1)
    let ask = try Mat(rows: 1, cols: 2, elements: [Float(1), 2])
    var ids = try Mat(rows: 1, cols: 6, elements: [Int32](repeating: -9, count: 6))
    var costs = try Mat(rows: 1, cols: 6, elements: [Float](repeating: -11, count: 6))
    // Visiting one leaf leaves two slots alone. Euclidean distances take
    // a Float square root, which can differ in its last bit.
    let rounding = Tolerance(maximum: 1e-6, share: 1)
    try tree.knnSearch(ask, knn: 6, searchK: 1, into: &ids, dists: &costs)
    try expect(ids, matches: "matches/limitedIds")
    try expect(costs, matches: "matches/limitedDists", rounding)
    try tree.knnSearch(ask, knn: 6, into: &ids, dists: &costs)
    try expect(ids, matches: "matches/defaultIds")
    try expect(costs, matches: "matches/defaultDists", rounding)
  }

  @Test func approximateSearchMetricsAndDiskIndexes() throws {
    let train = try training(), query = try query()
    var sizes = [Double]()
    // Angular and Euclidean distance reduce single-precision products and take square roots.
    let rounding = Tolerance(maximum: 1e-6, share: 1)
    for metric: ANNIndex.Distance in [.euclidean, .manhattan, .angular, .dotproduct, .hamming] {
      let name = "matches/ann\(metric.rawValue)"
      let index = try ANNIndex.create(3, distType: metric)
      try index.setSeed(791)
      let data = try metric == .hamming ? CV.convertScaleAbs(train) : train
      let ask = try metric == .hamming ? CV.convertScaleAbs(query) : query
      try index.addItems(data)
      try index.build(trees: 3)
      sizes += try [Double(index.getItemNumber()), Double(index.getTreeNumber())]
      let neighbors = try index.knnSearch(ask, knn: 3, searchK: 60)
      try expect(neighbors.indices, matches: name + "Ids")
      try expect(neighbors.dists, matches: name + "Distances", rounding)
    }
    try withMediaDirectory { directory in
      let path = directory.appendingPathComponent("search.ann").path
      let index = try ANNIndex.create(3)
      try index.setSeed(71)
      #expect(throws: OpenCVError.self) { try index.build(trees: 2) }
      try index.addItems(train)
      try index.build(trees: 2)
      try index.save(path, prefault: true)
      let loaded = try ANNIndex.create(3)
      try loaded.load(path, prefault: true)
      var ids = Mat(), distances = Mat()
      try loaded.knnSearch(query, knn: 2, into: &ids, dists: &distances)
      try expect(ids, matches: "matches/annLoaded")
      try expect(distances, matches: "matches/annLoadedDistances", rounding)
      let disk = try ANNIndex.create(3)
      sizes.append(try disk.setOnDiskBuild(directory.appendingPathComponent("disk.ann").path) ? 1 : 0)
      try disk.addItems(train)
      try disk.build(trees: 2)
      try disk.knnSearch(query, knn: 2, into: &ids, dists: &distances)
      try expect(ids, matches: "matches/annDisk")
      try expect(distances, matches: "matches/annDiskDistances", rounding)
    }
    try expectNumbers(sizes, "matches/sizes")
  }
}
