import CLegoCV
import CLegoCVTesting
import Synchronization
import Testing
@testable import LegoCV

/// A wrapper written the way generated code wraps an OpenCV class.
final class Keeper {
  let handle: OpaquePointer

  init() { handle = lcvt_keeper_new()! }
  deinit { lcvt_keeper_free(handle) }

  var state: Mat {
    get throws(OpenCVError) { try Mat.make { lcvt_keeper_state(handle, &$0) } }
  }
  func setState(_ value: Mat) throws(OpenCVError) {
    try value.withArgumentHandle("Keeper.state", keeping: .writing) { m throws(OpenCVError) in
      try check(lcvt_keeper_set_state(handle, m))
    }
  }
  /// A method that keeps its argument, declared in one of three ways.
  func keep(_ value: Mat, keeping: Mat.Keeping) throws(OpenCVError) {
    try value.withArgumentHandle("Keeper.keep", keeping: keeping) { m throws(OpenCVError) in
      try check(lcvt_keeper_set_state(handle, m))
    }
  }
  func sum(_ value: Mat) throws(OpenCVError) -> Double {
    var result = 0.0
    try value.withArgumentHandle("Keeper.sum") { m throws(OpenCVError) in
      try check(lcvt_keeper_sum(handle, m, &result))
    }
    return result
  }
  /// Methods that write to an argument they declare as an input.
  func change(_ value: Mat) throws(OpenCVError) {
    try value.withArgumentHandle("Keeper.change") { m throws(OpenCVError) in
      var items: OpaquePointer? = m
      try check(lcvt_keeper_change(handle, &items, 1))
    }
  }
  func changeAll(_ values: [Mat]) throws(OpenCVError) {
    try values.withArgumentHandles("Keeper.changeAll") { items, count throws(OpenCVError) in
      try check(lcvt_keeper_change(handle, items, count))
    }
  }
  func createState(rows: Int32, cols: Int32) throws(OpenCVError) {
    try check(lcvt_keeper_create_state(handle, rows, cols))
  }
  func step() throws(OpenCVError) -> Mat { try Mat.make { lcvt_keeper_step(handle, &$0) } }
  func fill(into destination: inout Mat) throws(OpenCVError) {
    try destination.withOutputHandle { dst throws(OpenCVError) in try check(lcvt_keeper_fill(handle, dst)) }
  }
  func update(_ value: inout Mat) throws(OpenCVError) {
    try value.withMutableHandle { m throws(OpenCVError) in try check(lcvt_keeper_update(handle, m)) }
  }
  func keepAll(_ values: [Mat], keeping: Mat.Keeping) throws(OpenCVError) {
    try values.withArgumentHandles("Keeper.keepAll", keeping: keeping) { items, count throws(OpenCVError) in
      try check(lcvt_keeper_set_all(handle, items, count))
    }
  }
  func all() throws(OpenCVError) -> [Mat] { try Mat.makeArray { lcvt_keeper_all(handle, &$0, &$1) } }
}

/// Collects the functions that kept an argument they were not expected to keep.
final class KeptArguments: Sendable {
  private let names = Mutex<[String]>([])
  var reported: [String] { names.withLock { $0 } }

  /// Runs `body` with the check on.
  static func check(_ body: () throws -> Void) rethrows -> [String] {
    let kept = KeptArguments()
    try Mat.$keptArgumentHandler.withValue({ name in kept.names.withLock { $0.append(name) } }) { try body() }
    return kept.reported
  }
}

/// Matrices that an OpenCV object keeps or returns never change a Swift value that nobody wrote to.
@Suite(.checksKeptArguments) struct KeptMatrixTests {
  let values: [UInt8] = [0, 1, 2, 3]

  @Test func aReturnedMatrixStaysAsItIs() throws {
    let keeper = Keeper()
    try keeper.setState(counting(rows: 2, cols: 2))
    let first = try keeper.step()
    _ = try keeper.step()
    #expect(try first.elements() == [1, 2, 3, 4] as [UInt8])
  }

  /// cv::Mat::create sets the shape before it allocates.
  @Test func aFailedAllocationInsideAnObjectGivesAnEmptyMatrix() throws {
    let keeper = Keeper()
    expectAllocationFailure { try keeper.createState(rows: 50, cols: 50) }
    let state = try keeper.state
    try #require(state.shape == [] && state.isEmpty)
    #expect(try state.copy().isEmpty)
    var filled = try counting(rows: 2, cols: 2)
    try keeper.fill(into: &filled)
    try #require(filled.shape == [])
    // A matrix without elements has no pixels either, but that is its real shape.
    try keeper.createState(rows: 0, cols: 50)
    #expect(try keeper.state.shape == [0, 50])
  }

  @Test func aMethodThatWritesToItsInputIsReported() throws {
    let keeper = Keeper()
    let value = try counting(rows: 4, cols: 4), region = try value.region(rows: 1..<3, cols: 1..<3)
    let single = try KeptArguments.check { try keeper.change(region) }
    #expect(single == ["Keeper.change (wrote to its input)"])
    let several = try KeptArguments.check { try keeper.changeAll([value, region]) }
    #expect(several == ["Keeper.changeAll (wrote to its input)"])
    #expect(try value.elements() == (0..<16).map { UInt8($0) })
  }

  @Test func aSetterKeepsACopy() throws {
    let keeper = Keeper()
    let value = try counting(rows: 2, cols: 2)
    try keeper.setState(value)
    _ = try keeper.step()
    #expect(try value.elements() == values)
    #expect(try keeper.state.elements() == [1, 2, 3, 4] as [UInt8])
  }

  @Test func aGetterGivesAMatrixOfItsOwn() throws {
    let keeper = Keeper()
    try keeper.setState(counting(rows: 2, cols: 2))
    let state = try keeper.state
    _ = try keeper.step()
    #expect(try state.elements() == values)
  }

  @Test func aFilledOutputIsItsOwn() throws {
    let keeper = Keeper()
    try keeper.setState(counting(rows: 2, cols: 2))
    var output = Mat()
    try keeper.fill(into: &output)
    _ = try keeper.step()
    #expect(try output.elements() == values)
    // Again into the same matrix, which now has pixels of the right size.
    try keeper.fill(into: &output)
    _ = try keeper.step()
    #expect(try output.elements() == [1, 2, 3, 4] as [UInt8])
  }

  @Test func anInOutArgumentThatIsKeptGetsItsOwnPixels() throws {
    let keeper = Keeper()
    var value = try counting(rows: 2, cols: 2)
    try keeper.update(&value)
    #expect(try value.elements() == [1, 2, 3, 4] as [UInt8])
    _ = try keeper.step()
    #expect(try value.elements() == [1, 2, 3, 4] as [UInt8])
  }

  /// If the copy after a successful call fails, the object must not retain a writable alias.
  @Test func failedCopiesLeaveOutputsIndependent() throws {
    let keeper = Keeper(), updater = Keeper()
    try keeper.setState(counting(rows: 2, cols: 2))
    var output = Mat()
    var changed = try counting(rows: 2, cols: 2)
    expectAllocationFailure { try keeper.fill(into: &output) }
    expectAllocationFailure { try updater.update(&changed) }
    _ = try keeper.step()
    _ = try updater.step()
    #expect(output.isEmpty)
    #expect(changed.isEmpty)
  }

  private func failNestedAllocation(_ source: Mat, outer: inout Mat, inner: inout Mat) {
    expectAllocationFailure {
      try source.withHandle { src throws(OpenCVError) in
        try outer.withOutputHandle { _ throws(OpenCVError) in
          try inner.withMutableHandle { dst throws(OpenCVError) in
            try check(cvtColorToGray(src, dst))
          }
        }
      }
    }
  }

  @Test func aFailedAllocationInsideNestedHandlesLeavesBothValid() throws {
    // Keep the input wider than 16 values so the allocation fails in
    // destination.create even when the checker adds padding to every row.
    let source = try counting(rows: 4, cols: 6, channels: 3)
    var outer = try counting(rows: 2, cols: 2)
    var inner = try counting(rows: 2, cols: 2)
    failNestedAllocation(source, outer: &outer, inner: &inner)
    try #require(outer.shape == [] && inner.shape == [])
    #expect(try outer.copy().isEmpty && inner.copy().isEmpty)
    #expect(throws: OpenCVError.self) { try inner.setElement(7 as UInt8, at: []) }
  }

  @Test func failedInputPackingPrecedesTheDestinationAllocation() throws {
    let source = try counting(rows: 4, cols: 6, channels: 3).region(rows: 0..<4, cols: 1..<5)
    var outer = try counting(rows: 2, cols: 2)
    var inner = try counting(rows: 2, cols: 2)
    failNestedAllocation(source, outer: &outer, inner: &inner)
    #expect(outer.shape == [])
    #expect(inner.shape == [2, 2])
    #expect(try inner.elements(as: UInt8.self) == values)
  }

  @Test func anArgumentKeptForWritingIsACopy() throws {
    let keeper = Keeper()
    let value = try counting(rows: 2, cols: 2)
    try keeper.keep(value, keeping: .writing)
    _ = try keeper.step()
    #expect(try value.elements() == values)
  }

  /// `.reading` is for objects that only read what they keep. A write in Swift then copies.
  @Test func anArgumentKeptForReadingIsCopiedBeforeASwiftWrite() throws {
    let keeper = Keeper()
    var value = try counting(rows: 2, cols: 2)
    try keeper.keep(value, keeping: .reading)
    try value.setElement(9 as UInt8, at: [0, 0])
    #expect(try keeper.state.elements() == values)

    try keeper.keepAll([value], keeping: .reading)
    try value.setElement(8 as UInt8, at: [0, 0])
    let first = try #require(keeper.all().first)
    #expect(try first.elements() == [9, 1, 2, 3] as [UInt8])
  }

  @Test func anArgumentThatIsKeptUnexpectedlyIsReported() throws {
    #expect(Mat.keptArgumentHandler != nil)
    let keeper = Keeper()
    let value = try counting(rows: 2, cols: 2)
    #expect(try KeptArguments.check { try keeper.keep(value, keeping: .no) } == ["Keeper.keep"])
    #expect(try KeptArguments.check { try keeper.keep(value, keeping: .reading) } == [])
    #expect(try KeptArguments.check { try keeper.keep(value, keeping: .writing) } == [])
    var sum = 0.0
    #expect(try KeptArguments.check { sum = try keeper.sum(value) } == [])
    #expect(sum == 6)
    let other = try counting(rows: 1, cols: 1)
    #expect(try KeptArguments.check { try keeper.keepAll([other, value], keeping: .no) } == ["Keeper.keepAll"])
    #expect(try KeptArguments.check { try keeper.keepAll([other, value], keeping: .writing) } == [])
  }

  /// Replacing a retained header with another for the same pixels leaves the original count unchanged.
  @Test func retainingAnAlreadyKeptArgumentIsReported() throws {
    let keeper = Keeper()
    let value = try counting(rows: 2, cols: 2)
    try keeper.keep(value, keeping: .reading)
    try keeper.keepAll([value, value], keeping: .reading)
    let reports = try KeptArguments.check {
      try keeper.keep(value, keeping: .no)
      try keeper.keepAll([value, value], keeping: .no)
    }
    #expect(reports == ["Keeper.keep", "Keeper.keepAll"])
  }

  @Test func anOutputSharingAnInputIsNotReportedAsRetained() throws {
    let keeper = Keeper()
    let value = try counting(rows: 2, cols: 2)
    var output = Mat()
    let reports = try KeptArguments.check {
      try value.withArgumentHandle("Keeper.echo") { input throws(OpenCVError) in
        try output.withOutputHandle { dst throws(OpenCVError) in
          try check(lcvt_keeper_set_state(keeper.handle, input))
          try check(lcvt_keeper_fill(keeper.handle, dst))
          try keeper.setState(Mat())  // Only the output still aliases the input.
        }
      }
    }
    #expect(reports.isEmpty)
    #expect(try output.elements() == values)
  }

  @Test func borrowedArgumentsNeedNoCopiesOutsideCheckMode() throws {
    let value = try counting(rows: 2, cols: 2)
    try Mat.$keptArgumentHandler.withValue(nil) {
      try value.withArgumentHandle("read") { input in
        #expect(input == value.storage.handle)
      }
      try [value].withArgumentHandles("readAll") { inputs, count in
        #expect(count == 1 && inputs?[0] == value.storage.handle)
      }
    }
  }

  @Test func keptArgumentsAreReportedEvenOnFailure() throws {
    let keeper = Keeper()
    let value = try counting(rows: 2, cols: 2)
    let reports = KeptArguments.check {
      #expect(throws: OpenCVError.self) {
        try value.withArgumentHandle("Keeper.keep") { m throws(OpenCVError) in
          try check(lcvt_keeper_set_state(keeper.handle, m))
          try check(lcvt_throw(LCVT_CV_ERROR))
        }
      }
      #expect(throws: OpenCVError.self) {
        try [value].withArgumentHandles("Keeper.keepAll") { items, count throws(OpenCVError) in
          try check(lcvt_keeper_set_all(keeper.handle, items, count))
          try check(lcvt_throw(LCVT_CV_ERROR))
        }
      }
    }
    #expect(reports == ["Keeper.keep", "Keeper.keepAll"])
  }

  @Test func vectors() throws {
    let keeper = Keeper()
    let (a, b) = (try counting(rows: 2, cols: 2), try counting(rows: 1, cols: 3))
    try keeper.keepAll([a, b], keeping: .writing)
    let kept = try keeper.all()
    #expect(kept.count == 2)
    _ = try keeper.step()
    #expect(try a.elements() == values && b.elements() == [0, 1, 2] as [UInt8])
    #expect(try kept[0].elements() == values && kept[1].elements() == [0, 1, 2] as [UInt8])
    #expect(try keeper.all().map { try $0.elements(as: UInt8.self) } == [[1, 2, 3, 4], [1, 2, 3]])
    try keeper.keepAll([], keeping: .writing)
    #expect(try keeper.all().isEmpty)
  }

  /// Generated code nests the helpers for a function with two outputs.
  @Test func twoOutputsCanBeNested() throws {
    let keeper = Keeper()
    try keeper.setState(counting(rows: 2, cols: 2))
    var (first, second) = (try counting(rows: 2, cols: 2), Mat())
    let result = try first.withOutputHandle { a throws(OpenCVError) in
      try second.withOutputHandle { b throws(OpenCVError) in
        try check(lcvt_keeper_fill(keeper.handle, a))
        try check(lcvt_keeper_fill(keeper.handle, b))
        return 7
      }
    }
    #expect(result == 7)
    _ = try keeper.step()
    #expect(try first.elements() == values && second.elements() == values)
    // The allocator can give a copy the same address as the discarded destination.
    // Compare the two live results instead.
    #expect(address(second) != address(first))
    // An error from the inner body leaves both valid.
    #expect(throws: OpenCVError.self) {
      try first.withOutputHandle { a throws(OpenCVError) in
        try second.withOutputHandle { _ throws(OpenCVError) in
          try check(lcvt_keeper_fill(keeper.handle, a))
          throw OpenCVError(code: -1, name: "Test", message: "stop", function: "")
        }
      }
    }
    // The first output shared the object's pixels when the error came, so it is empty now.
    #expect(first.isEmpty && second.isEmpty)
    _ = try keeper.step()
    #expect(first.isEmpty)
  }

  /// An inner call can finish before the outer one writes, even for two results of the same size.
  @Test func nestedOutputsReuseTheirOwnPixels() throws {
    let source = try counting(rows: 2, cols: 2, channels: 3)
    var first = try Mat(rows: 2, cols: 2)
    var second = try Mat(rows: 2, cols: 2)
    let (a, b) = (address(first), address(second))
    try first.withOutputHandle { dst throws(OpenCVError) in
      try source.convert(.bgr2gray, into: &second)
      try source.withHandle { src throws(OpenCVError) in try check(cvtColorToGray(src, dst)) }
    }
    #expect(address(first) == a)
    #expect(address(second) == b)
    #expect(try first.elements(as: UInt8.self) == second.elements(as: UInt8.self))
  }

  @Test func twoNewOutputsCanBeNested() throws {
    let keeper = Keeper()
    try keeper.setState(counting(rows: 2, cols: 2))
    let (a, b): (Mat, Mat) = try Mat.output { first throws(OpenCVError) in
      try Mat.output { second throws(OpenCVError) in
        try check(lcvt_keeper_fill(keeper.handle, first))
        try check(lcvt_keeper_fill(keeper.handle, second))
      }
    }
    _ = try keeper.step()
    #expect(try a.elements() == values && b.elements() == values)
    #expect(address(a) != address(b))
  }

  private func withKalman(_ body: (OpaquePointer, Mat) throws -> Void) throws {
    var handle: OpaquePointer?
    try check(lcvt_kalman_new(&handle))
    let kalman = try #require(handle)
    defer { lcvt_kalman_free(kalman) }
    let start = try Mat(rows: 2, cols: 1, elements: [1, 2] as [Float])
    try start.withArgumentHandle("KalmanFilter.statePost", keeping: .writing) { m throws(OpenCVError) in
      try check(lcvt_kalman_set_state_post(kalman, m))
    }
    try body(kalman, start)
  }

  @Test func kalmanPredictionDoesNotChangeAfterTheNextCall() throws {
    try withKalman { kalman, _ in
      func predict() throws -> Mat { try Mat.make { lcvt_kalman_predict(kalman, &$0) } }
      let first = try predict()
      #expect(try first.elements() == [3, 2] as [Float])
      #expect(try predict().elements() == [5, 2] as [Float])
      #expect(try first.elements() == [3, 2] as [Float])
    }
  }

  @Test func kalmanStatePostDoesNotShareTheSetterOrGetterPixels() throws {
    try withKalman { kalman, start in
      func statePost() throws -> Mat { try Mat.make { lcvt_kalman_state_post(kalman, &$0) } }
      let before = try statePost()
      _ = try Mat.make { lcvt_kalman_predict(kalman, &$0) }
      #expect(try statePost().elements() == [3, 2] as [Float])
      #expect(try start.elements() == [1, 2] as [Float])
      #expect(try before.elements() == [1, 2] as [Float])
    }
  }

  @Test func kalmanAllocationFailureIsAnError() {
    var handle: OpaquePointer?
    defer { lcvt_kalman_free(handle) }
    expectAllocationFailure { try check(lcvt_kalman_new(&handle)) }
    #expect(handle == nil)
  }
}

private func cvtColorToGray(_ src: OpaquePointer, _ dst: OpaquePointer) -> lcv_status {
  lcv_imgproc_cvtColor(src, dst, Int32(ColorConversionCodes.bgr2gray.rawValue), 0, 0)
}
