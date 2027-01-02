import Foundation
import LegoCV
import Testing

/// OpenCV reads index files and index parameters without checking them. What it can't use has to be an error.
@Suite struct SavedSearchTests {
  private typealias Flann = CV.flann
  private typealias Kind = (name: String, binary: Bool, params: Flann.IndexParams)

  private func bits(_ rows: Int = 300, seed: UInt64 = 7) throws -> Mat {
    var state = seed
    return try Mat(rows: rows, cols: 32, elements: (0..<rows * 32).map { _ in
      state = state &* 6364136223846793005 &+ 1442695040888963407
      return UInt8(truncatingIfNeeded: state >> 40)
    })
  }

  private func points(_ rows: Int = 300) throws -> Mat {
    try Mat(rows: rows, cols: 8, elements: (0..<rows * 8).map { Float(($0 * $0 * 37 + $0 * 11) % 1009) / 8 })
  }

  private func features(_ kind: Kind) throws -> Mat { try kind.binary ? bits() : points() }

  private func single() throws -> Flann.IndexParams {
    let params = try Flann.IndexParams()
    try params.setAlgorithm(.kdtreeSingle)
    return params
  }

  /// Every kind of index that can be saved, with each distance it supports.
  private func kinds() throws -> [Kind] {
    try [("linear", false, Flann.LinearIndexParams()), ("linear bits", true, Flann.LinearIndexParams()),
         ("trees", false, Flann.KDTreeIndexParams(trees: 3)), ("means", false, Flann.KMeansIndexParams(branching: 4)),
         ("means bits", true, Flann.KMeansIndexParams(branching: 4)),
         ("composite", false, Flann.CompositeIndexParams(trees: 2, branching: 4)), ("tree", false, single()),
         ("clusters", false, Flann.HierarchicalClusteringIndexParams(branching: 4, leafSize: 10)),
         ("cluster bits", true, Flann.HierarchicalClusteringIndexParams(branching: 4, leafSize: 10)),
         // Tuning takes seconds. With this few samples OpenCV chooses a linear search.
         ("autotuned", false, Flann.AutotunedIndexParams(sampleFraction: 0.1)),
         // Every bucket of these tables is within the probe level, so the search is exact.
         ("hashes", true, Flann.LshIndexParams(tableNumber: 2, keySize: 6, multiProbeLevel: 6))]
  }

  private func distances(_ kind: Kind) -> [Flann.Distance] {
    kind.binary ? [.hamming] : kind.name == "autotuned" ? [.l2] : [.l2, .l1]
  }

  @Test func savedLSHTablesCanBeSearched() throws {
    let train = try bits(), query = try bits(5, seed: 99)
    let exact = try Flann.Index(features: train, params: Flann.LinearIndexParams(), distType: .hamming)
      .knnSearch(query, knn: 4).dists
    try withMediaDirectory { directory in
      let path = directory.appendingPathComponent("lsh.idx").path
      // The key sizes are smaller and larger than the 20 bits that OpenCV assumes after loading.
      for (key, level) in [(6, 6), (24, 0)] {
        let params = try Flann.LshIndexParams(tableNumber: 2, keySize: key, multiProbeLevel: level)
        try Flann.Index(features: train, params: params, distType: .hamming).save(path)
        let loaded = try Flann.Index()
        #expect(try loaded.load(train, filename: path))
        let saved = try Flann.SavedIndexParams(filename: path)
        let rebuilt = try Flann.Index()
        try rebuilt.build(train, params: saved)
        let matcher = try FlannBasedMatcher(indexParams: saved)
        try matcher.add([train])
        for index in try [loaded, rebuilt, Flann.Index(features: train, params: saved)] {
          #expect(try index.getAlgorithm() == .lsh && index.getDistance() == .hamming)
          #expect(try index.knnSearch(train, knn: 1).indices.elements(as: Int32.self) == (0..<300).map { $0 })
          if key == 6 { #expect(try index.knnSearch(query, knn: 4).dists.elements(as: Int32.self) == exact.elements(as: Int32.self)) }
          // OpenCV has no radius search for these tables.
          expectError(code: -213, containing: "radiusSearch") {
            _ = try index.radiusSearch(query.region(rows: 0..<1, cols: 0..<32), radius: 90, maxResults: 4)
          }
        }
        #expect(try matcher.match(train).map(\.trainIdx) == Array(0..<300))
        #expect(try matcher.match(train, trainDescriptors: train).map(\.trainIdx) == Array(0..<300))
        #expect(try matcher.knnMatch(train, k: 1).map { $0.map(\.trainIdx) } == (0..<300).map { [$0] })
        try loaded.save(path)
        #expect(try Flann.Index(features: train, params: saved).knnSearch(train, knn: 1).dists.elements(as: Int32.self)
          .allSatisfy { $0 == 0 })
      }
    }
  }

  @Test func everySavedIndexFindsTheSameNeighbors() throws {
    try withMediaDirectory { directory in
      for kind in try kinds() {
        for distance in distances(kind) {
          let path = directory.appendingPathComponent("any.idx").path
          let train = try features(kind), one = try train.region(rows: 7..<8, cols: 0..<train.cols)
          let everything = try Flann.SearchParams(checks: 2000)
          let index = try Flann.Index(features: train, params: kind.params, distType: distance)
          try index.save(path)
          let loaded = try Flann.Index()
          #expect(try loaded.load(train, filename: path), "\(kind.name)")
          for restored in try [loaded, Flann.Index(features: train, params: Flann.SavedIndexParams(filename: path))] {
            let before = try index.knnSearch(train, knn: 3, params: everything)
            let after = try restored.knnSearch(train, knn: 3, params: everything)
            #expect(try doubles(after.dists) == doubles(before.dists), "\(kind.name)")
            guard kind.name != "hashes" else { continue }
            let near = try index.radiusSearch(one, radius: 95, maxResults: 300, params: everything)
            let again = try restored.radiusSearch(one, radius: 95, maxResults: 300, params: everything)
            #expect(try again.result == near.result && doubles(again.dists) == doubles(near.dists), "\(kind.name)")
          }
          // A matcher always builds its index for the Euclidean or Hamming distance. A saved one keeps its own.
          let matcher = try FlannBasedMatcher(indexParams: Flann.SavedIndexParams(filename: path), searchParams: everything)
          #expect(try matcher.match(train, trainDescriptors: train).allSatisfy { $0.distance == 0 }, "\(kind.name)")
        }
      }
    }
  }

  @Test func missingSavedIndexFailsInEveryMatcherCall() throws {
    let train = try points(), query = try train.region(rows: 0..<2, cols: 0..<8)
    try withMediaDirectory { directory in
      let path = directory.appendingPathComponent("later.idx").path
      let matcher = try FlannBasedMatcher(indexParams: Flann.SavedIndexParams(filename: path))
      func expectFailures() throws {
        let calls: [() throws -> Void] = [
          { try matcher.train() }, { _ = try matcher.match(query) }, { _ = try matcher.knnMatch(query, k: 2) },
          { _ = try matcher.radiusMatch(query, maxDistance: 5) }, { _ = try matcher.match(query, trainDescriptors: train) },
          { _ = try matcher.knnMatch(query, trainDescriptors: train, k: 2) },
          { _ = try matcher.radiusMatch(query, trainDescriptors: train, maxDistance: 5) }
        ]
        for call in calls { expectError(code: Code.badArgument, containing: "saved FLANN index", call) }
      }
      try matcher.add([train])
      try expectFailures()
      // An index for other descriptors is as good as none.
      try Flann.Index(features: query, params: Flann.LinearIndexParams()).save(path)
      try expectFailures()
      try Flann.Index(features: train, params: Flann.KDTreeIndexParams()).save(path)
      #expect(try matcher.match(query).map(\.trainIdx) == [0, 1])
      #expect(try matcher.radiusMatch(query, trainDescriptors: train, maxDistance: 1).map { $0.map(\.trainIdx) } == [[0], [1]])
    }
  }

  @Test func damagedIndexFilesAreErrors() throws {
    try withMediaDirectory { directory in
      let url = directory.appendingPathComponent("damaged.idx"), path = url.path
      for kind in try kinds() {
        let train = try features(kind), query = try train.region(rows: 0..<4, cols: 0..<train.cols)
        try Flann.Index(features: train, params: kind.params, distType: kind.binary ? .hamming : .l2).save(path)
        let whole = try Data(contentsOf: url)
        func search(_ data: Data) throws {
          try data.write(to: url)
          let index = try Flann.Index()
          if try index.load(train, filename: path) { _ = try index.knnSearch(query, knn: 3) }
        }
        for length in [0, 11, 55, 59, whole.count * 2 / 3, whole.count - 1] where length < whole.count {
          #expect(throws: OpenCVError.self, "\(kind.name) cut to \(length) bytes") { try search(whole.prefix(length)) }
        }
        // Any four bytes can hold an index, a count or an offset. A search may succeed or fail but must end.
        for (i, at) in stride(from: 56, to: whole.count - 4, by: max(4, whole.count / 160 / 4 * 4)).enumerated() {
          var data = whole
          let value = [Int32.max, -1, 1 << 20, 301][i % 4]
          withUnsafeBytes(of: value) { data.replaceSubrange(at..<at + 4, with: $0) }
          do { try search(data) } catch is OpenCVError {}
        }
      }
    }
  }

  @Test func parametersThatNeverFinishOrReadOutsideAreErrors() throws {
    let train = try points(), same = try Mat(rows: 300, cols: 8, elements: [Float](repeating: 1, count: 2400))
    let codes = try bits()
    func reject(_ params: Flann.IndexParams, _ features: Mat, _ message: String) {
      let distance: Flann.Distance = features.depth == .uint8 ? .hamming : .l2
      expectError(code: Code.badArgument, containing: message) {
        _ = try Flann.Index(features: features, params: params, distType: distance)
      }
      expectError(code: Code.badArgument, containing: message) {
        _ = try FlannBasedMatcher(indexParams: params).match(features, trainDescriptors: features)
      }
    }
    for trees in [0, -1, 1025] {
      try reject(Flann.KDTreeIndexParams(trees: trees), train, "trees")
      try reject(Flann.CompositeIndexParams(trees: trees), train, "trees")
      try reject(Flann.HierarchicalClusteringIndexParams(trees: trees), train, "trees")
    }
    for branching in [1, -3, 65537] {
      try reject(Flann.KMeansIndexParams(branching: branching), train, "branching")
      try reject(Flann.HierarchicalClusteringIndexParams(branching: branching), train, "branching")
    }
    try reject(Flann.HierarchicalClusteringIndexParams(leafSize: 0), train, "leaf_size")
    for centers in [Flann.CentersInit.kmeanspp, .groupwise] {
      try reject(Flann.HierarchicalClusteringIndexParams(centersInit: centers), same, "equal vectors")
      let fits = try Flann.HierarchicalClusteringIndexParams(centersInit: centers, leafSize: 301)
      #expect(try Flann.Index(features: same, params: fits).knnSearch(same, knn: 1).dists.elements(as: Float.self).max() == 0)
    }
    for (name, value) in [("leaf_max_size", 0), ("dim", 9)] {
      let params = try single()
      try params.setInt(name, value: value)
      reject(params, train, name)
    }
    for (tables, key, level) in [(0, 10, 1), (4, 0, 1), (4, 33, 0), (4, 10, -1), (4, 32, 0), (1, 30, 30)] {
      try reject(Flann.LshIndexParams(tableNumber: tables, keySize: key, multiProbeLevel: level), codes, "LSH")
    }
    for (precision, weight, sample) in [(Float.nan, Float(0), Float(0.5)), (0.8, -1, 0.5), (0.8, 0, 2), (0.8, 0, 0)] {
      try reject(Flann.AutotunedIndexParams(targetPrecision: precision, buildWeight: weight, sampleFraction: sample), train, "needs a")
    }
  }

  @Test func coordinatesHaveToBeFinite() throws {
    let train = try points(), query = try train.region(rows: 0..<2, cols: 0..<8).copy()
    for value in [Float.nan, .infinity, 1e20] {
      var values = try query.elements(as: Float.self)
      values[3] = value
      let bad = try Mat(rows: 2, cols: 8, elements: values)
      for kind in try kinds() where !kind.binary {
        expectError(code: Code.badArgument, containing: "finite values") { _ = try Flann.Index(features: bad, params: kind.params) }
      }
      let index = try Flann.Index(features: train, params: Flann.KDTreeIndexParams())
      expectError(code: Code.badArgument, containing: "finite values") { _ = try index.knnSearch(bad, knn: 1) }
      expectError(code: Code.badArgument, containing: "finite values") {
        _ = try index.radiusSearch(bad.region(rows: 0..<1, cols: 0..<8), radius: 1, maxResults: 1)
      }
      let matcher = try FlannBasedMatcher()
      expectError(code: Code.badArgument, containing: "finite values") { _ = try matcher.match(bad, trainDescriptors: train) }
      expectError(code: Code.badArgument, containing: "finite values") { _ = try matcher.match(query, trainDescriptors: bad) }
    }
    let index = try Flann.Index(features: train, params: Flann.LinearIndexParams())
    let one = try query.region(rows: 0..<1, cols: 0..<8)
    expectError(code: Code.badArgument, containing: "radius") { _ = try index.radiusSearch(one, radius: .nan, maxResults: 1) }
    for eps in [Float.nan, -1, 1e7] {
      expectError(code: Code.badArgument, containing: "eps") { _ = try index.knnSearch(query, knn: 1, params: Flann.SearchParams(eps: eps)) }
    }
    // The result has room for at most one place per vector, whatever the limit.
    #expect(try index.radiusSearch(one, radius: 1e9, maxResults: .max32).result == 300)
    expectError(code: Code.badArgument, containing: "number of neighbors") { _ = try index.knnSearch(query, knn: .max32) }
  }
}

private extension Int {
  static var max32: Int { Int(Int32.max) }
}
