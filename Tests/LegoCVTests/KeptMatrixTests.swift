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
    do {
      lcvt_fail_allocations(true)
      defer { lcvt_fail_allocations(false) }
      let fill = #expect(throws: OpenCVError.self) { try keeper.fill(into: &output) }
      #expect(fill?.code == Code.noMemory)
      let update = #expect(throws: OpenCVError.self) { try updater.update(&changed) }
      #expect(update?.code == Code.noMemory)
    }
    _ = try keeper.step()
    _ = try updater.step()
    #expect(output.isEmpty)
    #expect(changed.isEmpty)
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
      try source.convert(.bgrToGray, into: &second)
      try source.withHandle { src throws(OpenCVError) in try check(lcv_cvt_color(src, dst, LCV_COLOR_BGR_TO_GRAY)) }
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
    lcvt_fail_allocations(true)
    defer { lcvt_fail_allocations(false) }
    let error = #expect(throws: OpenCVError.self) { try check(lcvt_kalman_new(&handle)) }
    #expect(error?.code == Code.noMemory && handle == nil)
  }
}
