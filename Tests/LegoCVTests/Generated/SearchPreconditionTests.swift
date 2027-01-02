import CLegoCVTesting
import Foundation
import Testing
@testable import LegoCV

extension PreconditionTests {
  @Test func savedLshIndexesAreRefused() throws {
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: file) }
    let data = try Mat(rows: 8, cols: 32, elements: (0..<256).map { UInt8($0) })
    func save(_ bits: Int32) throws {
      try data.withHandle { handle throws(OpenCVError) in
        try unsafe check(lcvt_save_lsh_index(handle, file.path, bits))
      }
    }
    let index = try CV.flann.Index()
    try save(12)
    rejected { _ = try index.load(data, filename: file.path) }
    try save(20)
    rejected { _ = try index.load(data, filename: file.path) }

    // FlannBasedMatcher with FLANN_INDEX_SAVED shares the same check.
    let config = """
      %YAML:1.0
      ---
      format: 3
      indexParams:
        - { name: algorithm, type: 9, value: 254 }
        - { name: filename, type: 7, value: "\(file.path)" }
      searchParams:
        - { name: checks, type: 4, value: 32 }

      """
    let storage = try FileStorage(filename: config, flags: [.read, .memory])
    let matcher = try FlannBasedMatcher()
    try matcher.read(storage.root())
    try matcher.add([data])
    rejected { try matcher.train() }

    // An autotuned file wrapping an LSH index is also refused before OpenCV constructs LshIndex.
    var bytes = try Data(contentsOf: file)
    let autotuned = Int32(255)
    let lsh = Int32(6)
    withUnsafeBytes(of: autotuned) { bytes.replaceSubrange(36..<40, with: $0) }
    // miniflann stores the distance code after the 56-byte header, then the nested index type.
    withUnsafeBytes(of: lsh) { bytes.replaceSubrange(60..<64, with: $0) }
    try bytes.write(to: file)
    rejected { _ = try index.load(data, filename: file.path) }

    // A non-FLANN file that happens to have 6 in the index_type slot reaches OpenCV's own check.
    bytes[0] = UInt8(ascii: "X")
    withUnsafeBytes(of: lsh) { bytes.replaceSubrange(36..<40, with: $0) }
    try bytes.write(to: file)
    let badHeader = #expect(throws: OpenCVError.self) { _ = try index.load(data, filename: file.path) }
    #expect(badHeader?.function != "operator()")
  }

  @Test func savedMatcherNeedsASearchableIndex() throws {
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: file) }
    let training = try Mat(rows: 3, cols: 2, elements: [Float(9), 9, 1, 3, -4, 0])
    let query = try Mat(rows: 1, cols: 2, elements: [Float(1), 2])
    func matcher() throws -> FlannBasedMatcher {
      // FLANN_INDEX_SAVED, with an index file supplied by the caller.
      let config = """
        %YAML:1.0
        ---
        format: 3
        indexParams:
          - { name: algorithm, type: 9, value: 254 }
          - { name: filename, type: 7, value: "\(file.path)" }
        searchParams:
          - { name: checks, type: 4, value: 32 }

        """
      let storage = try FileStorage(filename: config, flags: [.read, .memory])
      let result = try FlannBasedMatcher()
      try result.read(storage.root())
      try result.add([training])
      return result
    }
    let missing = try matcher()
    rejected { try missing.train() }
    rejected { _ = try missing.match(query) }
    rejected { _ = try missing.knnMatch(query, k: 1) }
    rejected { _ = try missing.radiusMatch(query, maxDistance: 2) }
    rejected { _ = try missing.match(query, trainDescriptors: training) }
    rejected { _ = try missing.knnMatch(query, trainDescriptors: training, k: 1) }
    rejected { _ = try missing.radiusMatch(query, trainDescriptors: training, maxDistance: 2) }

    try training.withHandle { handle throws(OpenCVError) in
      try unsafe check(lcvt_save_search_index(handle, file.path))
    }
    let loaded = try matcher()
    try loaded.train()
    #expect(try loaded.match(query).first?.trainIdx == 1)
    #expect(try loaded.knnMatch(query, k: 1).first?.first?.trainIdx == 1)
    #expect(try loaded.radiusMatch(query, maxDistance: 2).first?.first?.trainIdx == 1)
    #expect(try loaded.match(query, trainDescriptors: training).first?.trainIdx == 1)
    #expect(try loaded.knnMatch(query, trainDescriptors: training, k: 1).first?.first?.trainIdx == 1)
    #expect(try loaded.radiusMatch(query, trainDescriptors: training, maxDistance: 2).first?.first?.trainIdx == 1)
  }

  @Test func radiusMatchChecksExplicitAndStoredMasks() throws {
    let matcher = try BFMatcher(normType: .l2, crossCheck: true)
    let query = try Mat(rows: 2, cols: 2, elements: [Float(0), 0, 3, 4])
    let training = try Mat(rows: 3, cols: 2, elements: [Float(0), 0, 3, 4, 9, 9])
    let mask = try ones(2, 3)
    rejected { _ = try matcher.radiusMatch(query, trainDescriptors: training, maxDistance: 1, mask: ones(1, 3)) }
    let explicit = try matcher.radiusMatch(query, trainDescriptors: training, maxDistance: 1, mask: mask)
    #expect(explicit.flatMap { $0 }.map(\.trainIdx) == [0, 1])
    try matcher.add([training])
    rejected { _ = try matcher.radiusMatch(query, maxDistance: 1, masks: [ones(2, 2)]) }
    rejected { _ = try matcher.radiusMatch(query, maxDistance: 1, masks: [mask, mask]) }
    rejected { _ = try matcher.radiusMatch(query, maxDistance: 1, masks: [Mat(rows: 2, cols: 3, depth: .float32)]) }
    let stored = try matcher.radiusMatch(query, maxDistance: 1, masks: [mask])
    #expect(stored == explicit)
  }

  @Test func annLoadChecksTheStoredNodeLayoutBeforeReplacingTheIndex() throws {
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: file) }
    let data = try Mat(rows: 6, cols: 8, elements: (1...48).map { Float($0) })
    let index = try ANNIndex.create(8)
    try index.addItems(data)
    try index.build(trees: 2)
    try index.save(file.path)
    rejected { try index.load(file.path + ".missing") }
    // Both 48-byte and 24-byte nodes divide the file size. Only one layout describes a tree.
    rejected { try ANNIndex.create(2).load(file.path) }
    rejected { try ANNIndex.create(8, distType: .angular).load(file.path) }
    let restored = try ANNIndex.create(8)
    try restored.load(file.path)
    rejected { try restored.load(file.path + ".missing") }
    #expect(try restored.getItemNumber() == data.rows)
    #expect(try restored.knnSearch(data, knn: 1).indices.elements(as: Int32.self) == Array(Int32(0)..<6))
  }

  @Test func annLayoutsRoundTrip() throws {
    let vectors = try Mat(rows: 32, cols: 8, elements: (1...256).map { Float(($0 * 13) % 29) })
    let bytes = try Mat(rows: 32, cols: 8, elements: (0..<256).map { UInt8($0) })
    for metric in [ANNIndex.Distance.angular, .dotproduct, .euclidean, .manhattan, .hamming] {
      let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
      defer { try? FileManager.default.removeItem(at: file) }
      let data = metric == .hamming ? bytes : vectors
      let original = try ANNIndex.create(8, distType: metric)
      try original.addItems(data)
      try original.build(trees: 2)
      let before = try original.knnSearch(data, knn: 1).indices.elements(as: Int32.self)
      try original.save(file.path)
      let restored = try ANNIndex.create(8, distType: metric)
      try restored.load(file.path)
      #expect(try restored.knnSearch(data, knn: 1).indices.elements(as: Int32.self) == before)
    }
  }
}
