import CLegoCVTesting
import Foundation
import Testing
@testable import LegoCV

extension PaddedInputTests {
  private func descriptorRows(_ binary: Bool) throws -> (query: Mat, items: Mat) {
    func rows(_ values: [UInt8], query: Bool) throws -> Mat {
      var pixels = values.flatMap { [UInt8](repeating: $0, count: 19) }
      if query {
        pixels[18] = 3
        pixels[37] = 3
      }
      return try binary
        ? Mat(rows: values.count, cols: 19, elements: pixels)
        : Mat(rows: values.count, cols: 19, elements: pixels.map(Float.init))
    }
    return try (rows([1, 9], query: true), rows([9, 1, 4], query: false))
  }

  @Test(arguments: [false, true])
  func severalNearestNeighbours(_ binary: Bool) throws {
    let (query, items) = try descriptorRows(binary)
    let name = binary ? "binary" : "float"
    let index = try ANNIndex.create(19, distType: binary ? .hamming : .euclidean)
    try index.addItems(padded(items))
    try index.build(trees: 2)
    for input in try [query, padded(query)] {
      let result = try index.knnSearch(input, knn: 1)
      try expect(result.indices, matches: "Generated/layout/\(name)Indices")
      try expect(result.dists, matches: "Generated/layout/\(name)Distances")
    }
  }

  @Test(arguments: [false, true])
  func linearSearchWithMultipleRows(_ binary: Bool) throws {
    var (query, items) = try descriptorRows(binary)
    if binary {
      // FLANN Hamming uses 32-byte binary descriptors here.
      items = try CV.copyMakeBorder(items, top: 0, bottom: 0, left: 0, right: 13, borderType: .constant)
      query = try CV.copyMakeBorder(query, top: 0, bottom: 0, left: 0, right: 13, borderType: .constant)
    }
    let name = binary ? "binary" : "float"
    try withMediaDirectory { directory in
      let path = directory.appendingPathComponent("linear.index").path
      try items.withHandle { handle throws(OpenCVError) in
        try unsafe check(lcvt_save_search_index(handle, path))
      }
      let index = try CV.flann.Index()
      try #require(try index.load(items, filename: path))
      for input in try [query, padded(query)] {
        let result = try index.knnSearch(input, knn: 1)
        try expect(result.indices, matches: "Generated/layout/\(name)LinearIndices")
        try expect(result.dists, matches: "Generated/layout/\(name)LinearDistances")
      }
    }
  }

  private func verifyMatches(
    _ matcher: DescriptorMatcher, query: Mat, train: Mat, name: String, prepare: () throws -> Void = {}
  ) throws {
    func verify(_ rows: [DMatch]) throws {
      let fields = rows.flatMap { [Double($0.queryIdx), Double($0.trainIdx), Double($0.imgIdx), Double($0.distance)] }
      try expectNumbers(fields, "layout/\(name)")
    }
    func verifyGroups(_ groups: [[DMatch]]) throws {
      #expect(groups.count == query.rows && groups.allSatisfy { $0.count == 1 })
      try verify(groups.flatMap { $0 })
    }
    try prepare()
    try verify(matcher.match(query, trainDescriptors: train))
    try prepare()
    try verifyGroups(matcher.knnMatch(query, trainDescriptors: train, k: 1))
    if matcher is FlannBasedMatcher {
      try verifyGroups(matcher.radiusMatch(query, trainDescriptors: train, maxDistance: 7))
    }
    try matcher.add([train])
    try prepare()
    try verify(matcher.match(query))
    try prepare()
    try verifyGroups(matcher.knnMatch(query, k: 1))
    if matcher is FlannBasedMatcher {
      try verifyGroups(matcher.radiusMatch(query, maxDistance: 7))
    }
    let kept = try matcher.getTrainDescriptors()
    try #require(kept.count == 1)
    #expect(kept[0].shape == train.shape && kept[0].depth == train.depth)
    #expect(try doubles(kept[0]) == doubles(train))
  }

  @Test(arguments: [false, true])
  func bruteForceDescriptors(_ binary: Bool) throws {
    let (query, train) = try descriptorRows(binary)
    for (a, b) in try [(query, train), (padded(query), train), (query, padded(train))] {
      let matcher = try BFMatcher.create(normType: binary ? .hamming : .l2)
      try verifyMatches(matcher, query: a, train: b, name: binary ? "binary" : "float")
    }
  }

  @Test func lightGlueDescriptors() throws {
    let data = try fixture("Generated/layout/network").elements(as: UInt8.self)
    let points = try Mat(rows: 3, cols: 2, elements: [Float(0), 1, 1, 2, 2, 0])
    func rows(_ values: [Float]) throws -> Mat {
      let samples = values.flatMap { [Float](repeating: 0, count: 18) + [$0] }
      return try Mat(rows: 3, cols: 19, elements: samples)
    }
    let query = try rows([0, 1, 2]), train = try rows([0.75, 0.5, 0.25])
    for (a, b) in try [(query, train), (padded(query), train), (query, padded(train))] {
      let matcher = try LightGlueMatcher.create(data)
      try verifyMatches(matcher, query: a, train: b, name: "lightGlue") {
        try matcher.setPairInfo(points, trainKpts: points)
      }
    }
  }

  @Test func flannDescriptors() throws {
    let (query, train) = try descriptorRows(false)
    for (a, b) in try [(query, train), (padded(query), train), (query, padded(train))] {
      try verifyMatches(FlannBasedMatcher.create(), query: a, train: b, name: "flann")
    }
  }
}
