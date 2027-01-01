import Foundation
import LegoCV
import Testing

@Suite(.checksKeptArguments) struct FlannTests {
  private func training() throws -> Mat {
    try Mat(rows: 6, cols: 3, elements: [Float(2), 9, 0, 4, 2, 1, 3, 6, 7, 8, -2, 3, 0, 0, 1, 5, 4, 3])
  }

  private func queries() throws -> Mat {
    try Mat(rows: 2, cols: 3, elements: [Float(3), 2, 1, 6, 4, 4])
  }

  private func parameters(_ params: CV.flann.IndexParams, _ name: String) throws {
    let (keys, types, strings, values) = try params.getAll()
    try #require(keys.count == types.count && strings.count == keys.count && values.count == keys.count)
    let entries = keys.indices.map { keys[$0] + "=" + (types[$0] == .string ? strings[$0] : "") + "\n" }
    #expect(try entries.joined() == referenceString("flann/\(name)Keys"))
    try expectNumbers(values + types.map { Double($0.rawValue) }, "flann/" + name)
  }

  @Test func indexAndSearchParameters() throws {
    let custom = try CV.flann.IndexParams()
    try custom.setAlgorithm(.linear)
    try custom.setString("title", value: "étoile")
    try custom.setDouble("weight", value: 2.625)
    try custom.setFloat("rate", value: -0.75)
    try custom.setBool("enabled", value: true)
    try custom.setInt("count", value: 7)
    try parameters(custom, "custom")
    let title = try custom.getString("title") + "/" + custom.getString("missing", defaultVal: "none")
    #expect(try title == referenceString("flann/title"))
    try expectNumbers([Double(custom.getInt("count")), Double(custom.getInt("missing", defaultVal: 9)),
                       custom.getDouble("weight"), custom.getDouble("missing", defaultVal: -2.25)], "flann/values")
    try parameters(CV.flann.LinearIndexParams(), "linear")
    try parameters(CV.flann.KDTreeIndexParams(), "defaultTrees")
    try parameters(CV.flann.KDTreeIndexParams(trees: 7), "trees")
    try parameters(CV.flann.CompositeIndexParams(trees: 2, branching: 5, iterations: 6, centersInit: .gonzales,
                                                cbIndex: 0.125), "composite")
    try parameters(CV.flann.AutotunedIndexParams(targetPrecision: 0.75, buildWeight: 0.0625,
                                                memoryWeight: 0.125, sampleFraction: 0.375), "auto")
    try parameters(CV.flann.HierarchicalClusteringIndexParams(branching: 7, centersInit: .kmeanspp, trees: 5,
                                                             leafSize: 21), "clusters")
    try parameters(CV.flann.KMeansIndexParams(branching: 6, iterations: 9), "means")
    try parameters(CV.flann.LshIndexParams(tableNumber: 5, keySize: 7, multiProbeLevel: 2), "lsh")
    try parameters(CV.flann.SavedIndexParams(filename: "saved.idx"), "saved")
    try parameters(CV.flann.SearchParams(), "search")
    try parameters(CV.flann.SearchParams(checks: 19, eps: 0.0625, sorted: false, exploreAllTrees: true), "explore")
    try expectMediaEnums([CV.flann.Algorithm.kdtree, CV.flann.CentersInit.kmeanspp,
                          CV.flann.Distance.hamming, CV.flann.FlannIndexType.string, CV.flann.Distance.cs,
                          CV.flann.Distance.kl, CV.flann.Distance.maxDist], "flann/enums")
  }

  @Test func epsilonChangesTheNearestPointAndRadiusMembership() throws {
    let params = try CV.flann.IndexParams()
    try params.setAlgorithm(.kdtreeSingle)
    try params.setInt("leaf_max_size", value: 1)
    let index = try CV.flann.Index(features: fixture("Generated/flann/searchData"), params: params)
    let query = try Mat(rows: 1, cols: 2, elements: [Float(0), 5.5])
    let approximate = try CV.flann.SearchParams(eps: 2)
    let exact = try index.knnSearch(query, knn: 1)
    let fast = try index.knnSearch(query, knn: 1, params: approximate)
    let nearest = try doubles(exact.indices) + doubles(exact.dists) + doubles(fast.indices) + doubles(fast.dists)
    try expectNumbers(nearest, "flann/epsilonNearest")

    let full = try index.radiusSearch(query, radius: 22, maxResults: 8)
    let limited = try index.radiusSearch(query, radius: 22, maxResults: 8, params: approximate)
    try expectNumbers([Double(full.result), Double(limited.result)], "flann/epsilonCounts")
    try expect(full.indices, matches: "Generated/flann/fullRadiusIds")
    try expect(full.dists, matches: "Generated/flann/fullRadiusDists")
    try expect(limited.indices, matches: "Generated/flann/fastRadiusIds")
    try expect(limited.dists, matches: "Generated/flann/fastRadiusDists")
  }

  @Test func rebuildAndRestoreAnIndex() throws {
    var states = [Double]()
    func record(_ index: CV.flann.Index) throws {
      states += try [Double(index.getAlgorithm().rawValue), Double(index.getDistance().rawValue)]
    }
    let train = try training(), query = try queries()
    let index = try CV.flann.Index(features: train, params: CV.flann.LinearIndexParams())
    try record(index)
    let (ids, squares) = try index.knnSearch(query, knn: 3)
    try expect(ids, matches: "Generated/flann/nearest")
    try expect(squares, matches: "Generated/flann/squared")
    try index.build(train, params: CV.flann.KDTreeIndexParams(trees: 1), distType: .l1)
    try record(index)
    var indices = ids, distances = squares
    let exhaustive = try CV.flann.SearchParams(checks: -1, eps: 0, sorted: true, exploreAllTrees: true)
    try index.knnSearch(query, knn: 2, params: exhaustive, into: &indices, dists: &distances)
    try expect(indices, matches: "Generated/flann/kdNearest")
    try expect(distances, matches: "Generated/flann/manhattan")
    try expect(ids, matches: "Generated/flann/nearest")
    try expect(squares, matches: "Generated/flann/squared")
    let first = try query.region(rows: 0..<1, cols: 0..<3)
    let close = try index.radiusSearch(first, radius: 6.5, maxResults: 5, params: CV.flann.SearchParams(checks: -1))
    states.append(Double(close.result))
    try expect(close.indices, matches: "Generated/flann/inRadius")
    try expect(close.dists, matches: "Generated/flann/radii")
    let count = try index.radiusSearch(first, radius: 6.5, maxResults: 5, into: &indices, dists: &distances)
    #expect(count == close.result)
    try expect(indices, matches: "Generated/flann/inRadius")
    try expect(distances, matches: "Generated/flann/radii")
    try withMediaDirectory { directory in
      let path = directory.appendingPathComponent("tree.idx").path
      try index.save(path)
      try index.release()
      #expect(throws: OpenCVError.self) { try index.knnSearch(query, knn: 1) }
      let loaded = try CV.flann.Index()
      states.append(try loaded.load(train, filename: path) ? 1 : 0)
      try record(loaded)
      let saved = try CV.flann.Index(features: train, params: CV.flann.SavedIndexParams(filename: path))
      try record(saved)
      for restored in [loaded, saved] {
        let found = try restored.knnSearch(query, knn: 2)
        try expect(found.indices, matches: "Generated/flann/loaded")
        try expect(found.dists, matches: "Generated/flann/loadedDists")
      }
    }
    try expectNumbers(states, "flann/states")
  }

  @Test func binaryDescriptorsAndMatcherParameters() throws {
    let bits = try Mat(rows: 3, cols: 16, elements: (0..<48).map { UInt8(5 * $0 + 3) })
    let lsh = try CV.flann.Index(features: bits, params: CV.flann.LshIndexParams(tableNumber: 4, keySize: 5,
                                                                                multiProbeLevel: 1))
    let found = try lsh.knnSearch(bits.region(rows: 1..<2, cols: 0..<16), knn: 1)
    let info = try [Double(lsh.getAlgorithm().rawValue), Double(lsh.getDistance().rawValue)]
    try expectNumbers(info + doubles(found.indices) + doubles(found.dists), "flann/binary")
    let matcher = try FlannBasedMatcher(indexParams: CV.flann.LinearIndexParams(),
                                        searchParams: CV.flann.SearchParams(checks: -1))
    let matches = try matcher.match(queries(), trainDescriptors: training())
    try expectNumbers(matches.flatMap { [Double($0.queryIdx), Double($0.trainIdx), Double($0.imgIdx),
                                         Double($0.distance)] }, "flann/matches")
  }

  @Test func savedIndexFailuresSurfaceDuringConstructionAndBuild() throws {
    let train = try training(), query = try queries()
    try withMediaDirectory { directory in
      let path = directory.appendingPathComponent("linear.idx").path
      let missing = directory.appendingPathComponent("missing.idx").path
      let source = try CV.flann.Index(features: train, params: CV.flann.LinearIndexParams())
      try source.save(path)
      let wrongWidth = try train.region(rows: 0..<6, cols: 0..<2).copy()
      let wrongDepth = try Mat(rows: train.rows, cols: train.cols, depth: .float64)
      for (features, file) in [(train, missing), (query, path), (wrongWidth, path), (wrongDepth, path)] {
        let saved = try CV.flann.SavedIndexParams(filename: file)
        expectError(code: Code.badArgument, containing: "saved FLANN index") {
          _ = try CV.flann.Index(features: features, params: saved)
        }
        let index = try CV.flann.Index(features: train, params: CV.flann.LinearIndexParams())
        expectError(code: Code.badArgument, containing: "saved FLANN index") {
          try index.build(features, params: saved)
        }
        #expect(try !index.load(features, filename: file))
        try index.build(train, params: CV.flann.SavedIndexParams(filename: path))
        let result = try index.knnSearch(query, knn: 3)
        try expect(result.indices, matches: "Generated/flann/nearest")
        try expect(result.dists, matches: "Generated/flann/squared")
      }
    }
  }

  @Test func shortBinaryRowsCannotBeReadAsFullBlocks() throws {
    let bits = try Mat(rows: 3, cols: 4, elements: [UInt8(1), 7, 10, 52, 33, 86, 220, 8, 6, 8, 1, 4])
    let params = try CV.flann.LshIndexParams(tableNumber: 4, keySize: 5, multiProbeLevel: 1)
    #expect(throws: OpenCVError.self) { try CV.flann.Index(features: bits, params: params) }
    let index = try CV.flann.Index()
    #expect(throws: OpenCVError.self) { try index.build(bits, params: params) }
    #expect(throws: OpenCVError.self) { try index.load(bits, filename: "missing.idx") }
    let matcher = try FlannBasedMatcher(indexParams: params)
    #expect(throws: OpenCVError.self) { try matcher.add([bits]) }
    #expect(throws: OpenCVError.self) { try matcher.match(bits, trainDescriptors: bits) }
    #expect(throws: OpenCVError.self) { try matcher.knnMatch(bits, trainDescriptors: bits, k: 1) }
    #expect(throws: OpenCVError.self) { try matcher.radiusMatch(bits, trainDescriptors: bits, maxDistance: 1) }
    // A brute-force matcher handles short descriptors.
    #expect(try BFMatcher(normType: .hamming).match(bits, trainDescriptors: bits).map(\.distance) == [0, 0, 0])
  }

  @Test func invalidShapesAndCounts() throws {
    let train = try training(), query = try queries(), params = try CV.flann.LinearIndexParams()
    #expect(throws: OpenCVError.self) { try CV.flann.Index(features: Mat(), params: params) }
    let index = try CV.flann.Index(features: train, params: params)
    #expect(throws: OpenCVError.self) { try index.knnSearch(query, knn: 0) }
    #expect(throws: OpenCVError.self) { try index.knnSearch(query, knn: 7) }
    #expect(throws: OpenCVError.self) { try index.radiusSearch(query, radius: 2, maxResults: 3) }
    #expect(throws: OpenCVError.self) { try index.build(Mat(), params: params) }
    #expect(throws: OpenCVError.self) { try index.build(train, params: params, distType: .minkowski) }
  }

  @Test func indexOwnsItsTrainingData() throws {
    try expectNoLeaks {
      for _ in 0..<32 {
        var input = try training()
        let index = try CV.flann.Index(features: input, params: CV.flann.LinearIndexParams())
        try CV.setIdentity(&input)
        let result = try index.knnSearch(queries(), knn: 3, params: CV.flann.SearchParams())
        try expect(result.indices, matches: "Generated/flann/nearest")
        try expect(result.dists, matches: "Generated/flann/squared")
      }
    }
  }
}
