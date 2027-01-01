import CLegoCV
import CLegoCVTesting
import Foundation
import Testing
@testable import LegoCV

// MARK: - Fixtures

/// Loads a file that `ReferenceFixtures` wrote. Tests/ReferenceFixtures/Fixtures.hpp has the format.
func fixture(_ name: String) throws -> Mat {
  let url = try #require(Bundle.module.url(forResource: "Fixtures/\(name)", withExtension: "lcvf"))
  let data = try Data(contentsOf: url)
  let end = try #require(data.firstIndex(of: UInt8(ascii: "\n")))
  let header = String(decoding: data[..<end], as: UTF8.self).split(separator: " ")
  try #require(header.count >= 4 && header[0] == "LCVF")
  let depth = try #require(Mat.Depth.allCases.first { "\($0)" == header[1] })
  let channels = try #require(Int(header[2]))
  let shape = header[4...].compactMap { Int($0) }
  try #require(shape.count == Int(header[3]))

  var mat = try Mat(shape: shape, depth: depth, channels: channels)
  let values = data[(end + 1)...]
  try mat.withUnsafeMutableBytes { bytes, _ in
    try #require(bytes.count == values.count)
    bytes.copyBytes(from: values)
  }
  return mat
}

/// How far a result may be from the reference. Use `.exact` unless a comment says why the function
/// can differ between CPUs. OpenCV picks different code for each, such as KleidiCV or Carotene on ARM.
struct Tolerance {
  /// The largest difference of any value.
  var maximum: Double
  /// The share of values that may differ at all.
  var share: Double

  static let exact = Tolerance(maximum: 0, share: 0)
  /// Rounding in another direction, in any number of places.
  static let rounding = Tolerance(maximum: 1, share: 1)
}

/// Compares a result with the fixture that C++ wrote, value by value.
func expect(
  _ result: Mat, matches name: String, _ tolerance: Tolerance = .exact,
  sourceLocation: SourceLocation = #_sourceLocation
) throws {
  let reference = try fixture(name)
  #expect(result.shape == reference.shape, sourceLocation: sourceLocation)
  #expect(result.channels == reference.channels, sourceLocation: sourceLocation)
  #expect(result.depth == reference.depth, sourceLocation: sourceLocation)
  let (actual, expected) = (try doubles(result), try doubles(reference))
  try #require(actual.count == expected.count, sourceLocation: sourceLocation)
  let differences = zip(actual, expected).map { abs($0 - $1) }.filter { $0 != 0 }
  let share = Double(differences.count) / Double(max(actual.count, 1))
  // A NaN is different from everything and fails both conditions.
  #expect(
    differences.allSatisfy { $0 <= tolerance.maximum } && share <= tolerance.share,
    "\(name): \(differences.count) of \(actual.count) values differ, by up to \(differences.max() ?? 0)",
    sourceLocation: sourceLocation)
}

/// All values of a matrix as `Double`.
func doubles(_ mat: Mat) throws -> [Double] {
  switch mat.depth {
  case .uint8: try mat.elements(as: UInt8.self).map(Double.init)
  case .int8: try mat.elements(as: Int8.self).map(Double.init)
  case .uint16: try mat.elements(as: UInt16.self).map(Double.init)
  case .int16: try mat.elements(as: Int16.self).map(Double.init)
  case .uint32: try mat.elements(as: UInt32.self).map(Double.init)
  case .int32: try mat.elements(as: Int32.self).map(Double.init)
  case .uint64: try mat.elements(as: UInt64.self).map(Double.init)
  case .int64: try mat.elements(as: Int64.self).map(Double.init)
  case .bfloat16: try mat.elements(as: BFloat16.self).map { Double(Float($0)) }
  case .float32: try mat.elements(as: Float.self).map(Double.init)
  case .float64: try mat.elements(as: Double.self)
  case .bool: try mat.elements(as: Bool.self).map { $0 ? 1 : 0 }
  case .float16, .float8E4M3FN, .float8E4M3FNUZ:
    throw UnsupportedFixture(depth: mat.depth)
  }
}
struct UnsupportedFixture: Error { var depth: Mat.Depth }

// MARK: - Memory

/// Runs `body` and checks that it releases every handle and every pixel buffer it creates.
func expectNoLeaks(sourceLocation: SourceLocation = #_sourceLocation, _ body: () throws -> Void) rethrows {
  lcvt_start_tracking()
  defer { lcvt_stop_tracking() }
  let balance = lcv_balance()
  try body()
  #expect(lcvt_allocated_buffers() > 0, "Nothing was tracked", sourceLocation: sourceLocation)
  #expect(lcvt_live_buffers() == 0, "Pixel buffers were not released", sourceLocation: sourceLocation)
  #expect(lcv_balance() == balance, "Handles or arrays were not released", sourceLocation: sourceLocation)
}

/// How many pixel buffers `body` allocates.
func allocations(_ body: () throws -> Void) rethrows -> Int {
  lcvt_start_tracking()
  defer { lcvt_stop_tracking() }
  try body()
  return Int(lcvt_allocated_buffers())
}

/// Force OpenCV pixel allocation to fail on this thread, and check the resulting error.
func expectAllocationFailure(sourceLocation: SourceLocation = #_sourceLocation, _ body: () throws -> Void) {
  lcvt_fail_allocations(true)
  defer { lcvt_fail_allocations(false) }
  let error = #expect(throws: OpenCVError.self, sourceLocation: sourceLocation, performing: body)
  #expect(error?.code == Code.noMemory, sourceLocation: sourceLocation)
}

// MARK: - Helpers

/// Where the pixels are, to see whether two values share them.
func address(_ mat: Mat) -> UInt { mat.withUnsafeBytes { UInt(bitPattern: $0.baseAddress) } }

/// OpenCV's name for the type, for example "CV_8UC3".
func cvTypeName(_ mat: Mat) -> String { mat.withHandle { String(cString: lcvt_type_name($0)) } }

func size(_ width: Int, _ height: Int) -> Size { Size(width: width, height: height) }

/// A matrix with the values 0, 1, 2... which wrap around.
func counting(rows: Int, cols: Int, channels: Int = 1) throws -> Mat {
  try Mat(
    rows: rows, cols: cols, channels: channels,
    elements: (0..<rows * cols * channels).map { UInt8(truncatingIfNeeded: $0) })
}

func expectError(
  code: Int, containing text: String, sourceLocation: SourceLocation = #_sourceLocation, _ body: () throws -> Void
) {
  let error = #expect(throws: OpenCVError.self, sourceLocation: sourceLocation, performing: body)
  #expect(error?.code == code, sourceLocation: sourceLocation)
  #expect(error?.message.contains(text) == true, "\(error?.message ?? "")", sourceLocation: sourceLocation)
}

/// OpenCV's error codes that the tests expect.
enum Code {
  static let noMemory = -4
  static let badArgument = -5
  static let badStep = -13
  static let badChannels = -15
  static let unmatchedFormats = -205
  static let unmatchedSizes = -209
  static let outOfRange = -211
  static let assertion = -215
}

// MARK: - Kept arguments

/// Fails a test if an OpenCV object keeps a matrix argument that its wrapper passes with
/// `keeping: .no`, or writes to it. Give it to every suite.
struct ChecksKeptArguments: SuiteTrait, TestTrait, TestScoping {
  var isRecursive: Bool { true }

  func provideScope(
    for test: Test, testCase: Test.Case?, performing function: @Sendable () async throws -> Void
  ) async throws {
    guard testCase != nil else { return try await function() }
    // OpenCV's thread and optimization settings can only change outside parallel work.
    _ = RuntimeTests.settings
    let report: @Sendable (String) -> Void = { name in
      Issue.record("\(name) kept or changed a matrix argument. Pass it with keeping: .reading or .writing.")
    }
    try await Mat.$keptArgumentHandler.withValue(report) { try await function() }
  }
}

extension Trait where Self == ChecksKeptArguments {
  static var checksKeptArguments: Self { Self() }
}
