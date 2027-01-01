internal import CLegoCV
internal import Darwin

public struct CVError: Error, Equatable, CustomStringConvertible {
  public let code: Int
  public let message: String
  public let function: String
  public var description: String { "OpenCV error \(code) in \(function): \(message)" }
}

@inline(__always)
func check(_ status: lcv_status) throws(CVError) {
  if status != 0 { throw lastError(status) }
}
@inline(never)
private func lastError(_ status: lcv_status) -> CVError {
  unsafe CVError(code: Int(status), message: String(cString: lcv_last_error_message()), function: String(cString: lcv_last_error_function()))
}

/// An image / matrix with value semantics: copies are O(1), the pixels are cloned on the first
/// write to a shared value. Safe to send across tasks because shared storage is never mutated.
public struct Mat: @unchecked Sendable {
  public enum Depth: Int32, Sendable { case uint8 = 0, int8, uint16, int16, int32, float32, float64 }

  @safe final class Storage {
    let raw: OpaquePointer
    init(raw: OpaquePointer) { unsafe self.raw = raw }
    deinit { unsafe lcv_mat_free(raw) }
  }
  var storage: Storage

  init(_ s: Storage) { storage = s }

  /// A zero-filled matrix.
  public init(rows: Int, cols: Int, depth: Depth = .uint8, channels: Int = 1) throws(CVError) {
    var p: OpaquePointer?
    try unsafe check(lcv_mat_new(Int32(rows), Int32(cols), depth.rawValue, Int32(channels), &p))
    unsafe storage = Storage(raw: p!)
  }
  public init() {
    var p: OpaquePointer?
    let status = unsafe lcv_mat_new(0, 0, 0, 1, &p)
    precondition(status == 0, "out of memory")
    unsafe storage = Storage(raw: p!)
  }

  public var rows: Int { unsafe Int(lcv_mat_rows(storage.raw)) }
  public var cols: Int { unsafe Int(lcv_mat_cols(storage.raw)) }
  public var channels: Int { unsafe Int(lcv_mat_channels(storage.raw)) }
  public var depth: Depth? { unsafe Depth(rawValue: lcv_mat_depth(storage.raw)) }
  public var bytesPerRow: Int { unsafe lcv_mat_step(storage.raw) }
  public var isEmpty: Bool { rows == 0 || cols == 0 }

  public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
    defer { withExtendedLifetime(storage) {} }
    return try unsafe body(UnsafeRawBufferPointer(start: lcv_mat_data(storage.raw), count: rows * bytesPerRow))
  }
  public mutating func withUnsafeMutableBytes<R>(_ body: (UnsafeMutableRawBufferPointer) throws -> R) throws -> R {
    if !isKnownUniquelyReferenced(&storage) {
      var p: OpaquePointer?
      try unsafe check(lcv_mat_clone(storage.raw, &p))
      unsafe storage = Storage(raw: p!)
    }
    defer { withExtendedLifetime(storage) {} }
    return try unsafe body(UnsafeMutableRawBufferPointer(start: lcv_mat_data(storage.raw), count: rows * bytesPerRow))
  }

  @inline(__always)
  static func produce(_ body: (OpaquePointer) -> lcv_status) throws(CVError) -> Mat {
    let out = Mat()
    try unsafe check(body(out.storage.raw))
    return out
  }
}

public enum ColorConversion: Sendable {
  case bgrToGray, grayToBGR, bgrToRGB
  var code: Int32 { switch self { case .bgrToGray: lcv_color_bgr2gray(); case .grayToBGR: lcv_color_gray2bgr(); case .bgrToRGB: lcv_color_bgr2rgb() } }
}
public enum Interpolation: Int32, Sendable { case nearest = 0, linear = 1, cubic = 2, area = 3 }
public struct KeyPoint: Sendable, Equatable { public var x, y, size, angle, response: Float; public var octave: Int }

extension Mat {
  public func converted(_ c: ColorConversion) throws(CVError) -> Mat {
    try Mat.produce { unsafe lcv_cvt_color(storage.raw, $0, c.code) }
  }
  /// Reuses `destination`'s buffer when it is uniquely owned and already has the right shape.
  public func convert(_ c: ColorConversion, into destination: inout Mat) throws(CVError) {
    if !isKnownUniquelyReferenced(&destination.storage) { destination = Mat() }
    try unsafe check(lcv_cvt_color(storage.raw, destination.storage.raw, c.code))
  }
  public func resized(width: Int, height: Int, interpolation: Interpolation = .linear) throws(CVError) -> Mat {
    try Mat.produce { unsafe lcv_resize(storage.raw, $0, Int32(width), Int32(height), interpolation.rawValue) }
  }
  public func gaussianBlurred(kernel: (width: Int, height: Int), sigmaX: Double, sigmaY: Double = 0) throws(CVError) -> Mat {
    try Mat.produce { unsafe lcv_gaussian_blur(storage.raw, $0, Int32(kernel.width), Int32(kernel.height), sigmaX, sigmaY) }
  }
  public func canny(low: Double, high: Double, aperture: Int = 3, l2Gradient: Bool = false) throws(CVError) -> Mat {
    try Mat.produce { unsafe lcv_canny(storage.raw, $0, low, high, Int32(aperture), l2Gradient ? 1 : 0) }
  }
  public func orb(maxFeatures: Int = 500) throws(CVError) -> (keyPoints: [KeyPoint], descriptors: Mat) {
    var p: UnsafeMutablePointer<lcv_keypoint>?; var n = 0
    let desc = Mat()
    try unsafe check(lcv_orb(storage.raw, Int32(maxFeatures), &p, &n, desc.storage.raw))
    defer { unsafe free(p) }
    let points = unsafe UnsafeBufferPointer(start: p, count: n).map { KeyPoint(x: $0.x, y: $0.y, size: $0.size, angle: $0.angle, response: $0.response, octave: Int($0.octave)) }
    return (points, desc)
  }
}
