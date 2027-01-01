import CLegoCV
import CLegoCVTesting
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct MemoryTests {
  /// Every way to create a matrix, and every function that makes one or fails.
  @Test func everythingIsReleased() throws {
    let scene = try fixture("input/scene")
    let corners = try fixture("input/corners")
    try expectNoLeaks {
      for i in 0..<200 {
        var image = try scene.copy()
        let region = try image.region(rows: 5..<50, cols: 5..<50)
        try image.setElement(UInt8(i), at: [0, 0])
        _ = try region.reshaped(to: [45 * 45], channels: 3)
        let shared = image
        try image.withMutableRow(3, as: UInt8.self) { $0[0] = 1 }
        var gray = try shared.converted(.bgrToGray)
        try image.convert(.bgrToGray, into: &gray)
        let small = try gray.resized(width: 20, height: 20)
        try small.gaussianBlur(kernel: (3, 3), sigmaX: 1, into: &gray)
        _ = try gray.canny(low: 10, high: 20)
        _ = try Mat(shape: [2, 3, 4], depth: .float64)
        _ = try Mat(rows: 1, cols: 3, elements: [1, 2, 3] as [Float])
        #expect(throws: OpenCVError.self) { try Mat().converted(.bgrToGray) }
        #expect(throws: OpenCVError.self) { try image.region(rows: 0..<1000, cols: 0..<1) }
        #expect(throws: OpenCVError.self) { try gray.gaussianBlur(kernel: (2, 2), sigmaX: 1, into: &image) }
      }
      for _ in 0..<5 { _ = try ORB.create(nfeatures: 20).detectAndCompute(corners, mask: Mat()) }
    }
  }

  @Test func wrappedMemoryIsReleased() throws {
    final class Owner: Sendable {
      let count: Counter
      init(_ count: Counter) { self.count = count; count.value += 1 }
      deinit { count.value -= 1 }
    }
    final class Counter: @unchecked Sendable { var value = 0 }
    let live = Counter()
    let memory = UnsafeMutableRawBufferPointer.allocate(byteCount: 64, alignment: 16)
    defer { memory.deallocate() }
    memory.initializeMemory(as: UInt8.self, repeating: 0)
    let bytes = UnsafeRawBufferPointer(memory)
    let balance = lcv_balance()
    for _ in 0..<1000 {
      var m = try Mat(wrapping: bytes, rows: 8, cols: 8, owner: Owner(live))
      let region = try m.region(rows: 1..<2, cols: 1..<2)
      if live.value != 1 { Issue.record("The owner is gone while it is needed") }
      try m.withUnsafeMutableBytes { bytes, _ in bytes[0] = 1 }
      withExtendedLifetime(region) {}
      #expect(throws: OpenCVError.self) { try Mat(wrapping: bytes, rows: 9, cols: 8, owner: Owner(live)) }
    }
    #expect(live.value == 0)
    #expect(lcv_balance() == balance)
  }

  /// Objects that keep matrices, vectors of matrices and the copies the rules make.
  @Test func keptMatricesAreReleased() throws {
    let value = try counting(rows: 4, cols: 4)
    try expectNoLeaks {
      for _ in 0..<200 {
        let keeper = Keeper()
        try keeper.setState(value)
        var output = try keeper.step()
        try keeper.fill(into: &output)
        try keeper.fill(into: &output)
        var changed = try keeper.state
        try keeper.update(&changed)
        try keeper.keepAll([value, changed], keeping: .writing)
        _ = try keeper.all()
        _ = try keeper.step()
        try keeper.keepAll([value], keeping: .reading)
      }
    }
  }

  /// New outputs, returned handles and vectors stay local until all their copies succeed.
  @Test func failedResultsReleaseEveryHandle() throws {
    try expectNoLeaks {
      let source = try counting(rows: 4, cols: 4, channels: 3)
      let keeper = Keeper()
      try keeper.setState(source)
      try keeper.keepAll([source, source], keeping: .reading)
      expectAllocationFailure { _ = try source.converted(.bgrToGray) }
      expectAllocationFailure { _ = try source.copy() }
      expectAllocationFailure { _ = try keeper.state }
      expectAllocationFailure { _ = try keeper.all() }
      #expect(try keeper.state.shape == source.shape)
      #expect(try keeper.all().count == 2)
    }
  }

  @Test func newHandleCopiesUnownedPixels() throws {
    try expectNoLeaks {
      let padded = try counting(rows: 4, cols: 4).region(rows: 1..<3, cols: 1..<3)
      // makeView leaves the handle untouched, so a later Swift copy cannot hide a missing clone.
      let result = try padded.withHandle { input throws(OpenCVError) in
        try Mat.makeView { lcvt_unowned(input, &$0) }
      }
      try #require(address(result) != address(padded))
      #expect(result.withHandle { lcv_mat_share_count($0) } == 1)
      #expect(result.bytesPerRow == 2 && padded.bytesPerRow == 4)
      #expect(try result.elements() == [5, 6, 9, 10] as [UInt8])
    }
  }

  @Test func copyOutReleasesEarlierHandlesWhenTheMiddleCopyFails() throws {
    try expectNoLeaks {
      let image = try counting(rows: 2, cols: 2)
      let before = lcv_balance()
      for _ in 0..<100 {
        expectAllocationFailure {
          _ = try image.withHandle { input throws(OpenCVError) in
            try Mat.makeArray { items, count in
              let status = lcvt_mixed_vector(input, &items, &count)
              #expect(status == Code.noMemory && items == nil && count == 0)
              return status
            }
          }
        }
        #expect(lcv_balance() == before)
        #expect(image.withHandle { lcv_mat_share_count($0) } == 1)
      }
    }
  }

  /// Proves that `expectNoLeaks` sees a matrix whose release is missing.
  @Test func aMissingReleaseIsNoticed() throws {
    lcvt_start_tracking()
    defer { lcvt_stop_tracking() }
    let balance = lcv_balance()
    var leaked: OpaquePointer?
    try check(lcv_mat_new([4, 4], 2, LCV_DEPTH_UINT8, 1, nil, 0, 0, &leaked))
    #expect(lcvt_live_buffers() == 1 && lcv_balance() == balance + 1)
    lcv_mat_free(leaked)
    #expect(lcvt_live_buffers() == 0 && lcv_balance() == balance)
  }
}

@Suite(.checksKeptArguments) struct ConcurrencyTests {
  @Test func manyReaders() async throws {
    let scene = try fixture("input/scene")
    let expected = try scene.converted(.bgrToGray).canny(low: 50, high: 150).elements(as: UInt8.self)
    try await withThrowingTaskGroup(of: [UInt8].self) { group in
      for _ in 0..<64 {
        group.addTask { try scene.converted(.bgrToGray).canny(low: 50, high: 150).elements() }
      }
      for try await result in group { #expect(result == expected) }
    }
  }

  /// Tasks write to their own copy and to their own region of one image, while others read it.
  @Test func writersDoNotDisturbEachOther() async throws {
    let original = try counting(rows: 16, cols: 16)
    let region = try original.region(rows: 4..<8, cols: 4..<8)
    try await withThrowingTaskGroup(of: Void.self) { group in
      for i in 0..<200 {
        group.addTask {
          var mine = i.isMultiple(of: 2) ? original : region
          for row in 0..<mine.rows {
            try mine.withMutableRow(row, as: UInt8.self) { pixels in
              for c in pixels.indices { pixels[c] = UInt8(i) }
            }
          }
          #expect(try mine.elements(as: UInt8.self).allSatisfy { $0 == UInt8(i) })
          #expect(try region.element(at: [0, 0]) == 68 as UInt8)
        }
      }
      try await group.waitForAll()
    }
    #expect(try original.elements() == (0..<256).map { UInt8($0) })
  }

  /// ThreadSanitizer found a race when empty arrays were made on several threads at once.
  @Test func emptyResultsOnManyThreads() async throws {
    let empty = try Mat(rows: 0, cols: 4)
    try await withThrowingTaskGroup(of: [UInt8].self) { group in
      for _ in 0..<200 { group.addTask { try empty.elements() } }
      for try await result in group { #expect(result.isEmpty) }
    }
    #expect(throws: OpenCVError.self) { try empty.elements(as: Float.self) }
  }

  /// The last owner writes in place, right after another task let go of the same pixels.
  @Test func ownershipMovesBetweenTasks() async throws {
    for _ in 0..<200 {
      var image = try counting(rows: 8, cols: 8)
      let region = try image.region(rows: 2..<4, cols: 2..<4)
      let task = Task {
        var region = region
        try region.setElement(1 as UInt8, at: [0, 0])
        return try region.elements(as: UInt8.self)
      }
      try image.withUnsafeMutableBytes { bytes, _ in for i in bytes.indices { bytes[i] = 200 } }
      #expect(try await task.value == [1, 19, 26, 27])
      #expect(try image.elements(as: UInt8.self).allSatisfy { $0 == 200 })
    }
  }
}
