internal import CLegoCV

/// OpenCV's free functions, constants and nested namespaces.
///
/// A function of the C++ namespace `cv` is a static method here, for example
/// `CV.cvtColor(_:code:)`. A nested namespace such as `cv::fisheye` is an enum inside this one.
/// Classes, structs and enums of `cv` are top-level types with their OpenCV name. The few whose
/// name Swift, Foundation or SwiftUI already uses are in here too, for example `CV.Range`.
public enum CV {}

// MARK: Numbers

extension Int {
  /// The value as a C++ `int`.
  var c: Int32 { get throws(OpenCVError) { try Int32(checking: self) } }
  /// The value as a C++ `size_t`.
  var size: Int {
    get throws(OpenCVError) {
      // OpenCV would take a negative number for a huge one.
      guard self >= 0 else { throw OpenCVError(status: lcv_fail_size(Int64(self))) }
      return self
    }
  }
}

// MARK: Lists

/// A type that can be an element of a list, or a field, in the C layer.
protocol Bridged {
  associatedtype CValue: BitwiseCopyable
  /// The C value. It and all memory it points to belong to `arena`.
  func lower(_ arena: inout Arena) throws(OpenCVError) -> CValue
  /// Takes over a C value made by the C layer, and frees its memory.
  static func lift(_ value: CValue) throws(OpenCVError) -> Self
}

/// Memory that only has to live as long as one call into the C layer.
@safe struct Arena: ~Copyable {
  private var blocks: [UnsafeMutableRawPointer] = unsafe []
  private var owners: [AnyObject] = []

  mutating func allocate<T: BitwiseCopyable>(_ type: T.Type, count: Int) -> UnsafeMutablePointer<T> {
    let pointer = UnsafeMutablePointer<T>.allocate(capacity: max(count, 1))
    unsafe blocks.append(UnsafeMutableRawPointer(pointer))
    return unsafe pointer
  }
  /// Keeps an object alive until `end()`.
  mutating func keep(_ owner: AnyObject) { owners.append(owner) }

  mutating func lower<T: Bridged>(_ value: T) throws(OpenCVError) -> T.CValue { try value.lower(&self) }
  /// A pointer to the C value, or nil to get OpenCV's default.
  mutating func lower<T: Bridged>(optional value: T?) throws(OpenCVError) -> UnsafePointer<T.CValue>? {
    guard let value else { return nil }
    let lowered = try value.lower(&self)
    let pointer = unsafe allocate(T.CValue.self, count: 1)
    unsafe pointer.initialize(to: lowered)
    return unsafe UnsafePointer(pointer)
  }

  mutating func end() {
    for unsafe block in unsafe blocks { unsafe block.deallocate() }
    unsafe blocks.removeAll()
    withExtendedLifetime(owners) {}
    owners.removeAll()
  }
}

extension Array: @unsafe Bridged where Element: Bridged {
  func lower(_ arena: inout Arena) throws(OpenCVError) -> lcv_array {
    let pointer = unsafe arena.allocate(Element.CValue.self, count: count)
    for index in indices {
      let value = try self[index].lower(&arena)
      unsafe (pointer + index).initialize(to: value)
    }
    return unsafe lcv_array(data: pointer, count: count)
  }
  static func lift(_ value: lcv_array) throws(OpenCVError) -> [Element] {
    defer { unsafe lcv_free(value.data) }
    guard let data = unsafe value.data, unsafe value.count > 0 else { return [] }
    let elements = unsafe UnsafeBufferPointer(
      start: data.assumingMemoryBound(to: Element.CValue.self), count: value.count)
    var result: [Element] = []
    result.reserveCapacity(elements.count)
    for index in elements.indices { result.append(try Element.lift(unsafe elements[index])) }
    return result
  }
}

extension String: @unsafe Bridged {
  func lower(_ arena: inout Arena) throws(OpenCVError) -> lcv_array { try unsafe Array(utf8).lower(&arena) }
  static func lift(_ value: lcv_array) throws(OpenCVError) -> String {
    String(decoding: try unsafe [UInt8].lift(value), as: UTF8.self)
  }
}

extension Int: Bridged {
  func lower(_ arena: inout Arena) throws(OpenCVError) -> Int32 { try c }
  static func lift(_ value: Int32) -> Int { Int(value) }
}
extension UInt8: Bridged {
  func lower(_ arena: inout Arena) -> UInt8 { self }
  static func lift(_ value: UInt8) -> UInt8 { value }
}
extension Bool: Bridged {
  func lower(_ arena: inout Arena) -> Bool { self }
  static func lift(_ value: Bool) -> Bool { value }
}
extension Float: Bridged {
  func lower(_ arena: inout Arena) -> Float { self }
  static func lift(_ value: Float) -> Float { value }
}
extension Double: Bridged {
  func lower(_ arena: inout Arena) -> Double { self }
  static func lift(_ value: Double) -> Double { value }
}

// MARK: Enums

/// A C++ enum with one value at a time. `other` keeps a value this version does not know.
public protocol OpenCVEnum: RawRepresentable, Hashable, Sendable where RawValue == Int {
  init(rawValue: Int)
}
/// A C++ enum whose values are combined with `|`.
public protocol OpenCVOptions: OptionSet, Hashable, Sendable where RawValue == Int {}

extension OpenCVEnum {
  var c: Int32 { get throws(OpenCVError) { try rawValue.c } }
  func lower(_ arena: inout Arena) throws(OpenCVError) -> Int32 { try c }
  static func lift(_ value: Int32) -> Self { Self(rawValue: Int(value)) }
}
extension OpenCVOptions {
  var c: Int32 { get throws(OpenCVError) { try rawValue.c } }
  func lower(_ arena: inout Arena) throws(OpenCVError) -> Int32 { try c }
  static func lift(_ value: Int32) -> Self { Self(rawValue: Int(value)) }
}

// MARK: Matrices

extension Mat: @unsafe Bridged {
  // Matrices inside value types and nested lists use the enclosing arena's lifetime.
  func lower(_ arena: inout Arena) -> OpaquePointer? {
    arena.keep(storage)
    return unsafe storage.handle
  }
  static func lift(_ value: OpaquePointer?) throws(OpenCVError) -> Mat {
    try Mat.make { out in
      unsafe out = value
      return 0
    }
  }

  static func liftArray(_ value: lcv_array) throws(OpenCVError) -> [Mat] {
    try Mat.makeArray { items, count in
      unsafe items = value.data?.assumingMemoryBound(to: OpaquePointer?.self)
      unsafe count = value.count
      return 0
    }
  }
}

extension Optional where Wrapped == Mat {
  @safe func withHandle<R>(_ body: (OpaquePointer?) throws(OpenCVError) -> R) throws(OpenCVError) -> R {
    guard let value = self else { return try body(nil) }
    return try value.withHandle { handle throws(OpenCVError) in try unsafe body(handle) }
  }

  @safe func withArgumentHandle<R>(
    _ function: String, keeping: Mat.Keeping, _ body: (OpaquePointer?) throws(OpenCVError) -> R
  ) throws(OpenCVError) -> R {
    guard let value = self else { return try body(nil) }
    return try value.withArgumentHandle(function, keeping: keeping) { handle throws(OpenCVError) in
      try unsafe body(handle)
    }
  }
}

extension Mat.Depth {
  var c: Int32 { cValue.rawValue }
}
/// Arguments such as `ddepth`, where nil means "the same as the input".
extension Mat.Depth? {
  var c: Int32 { self?.c ?? -1 }
  static func lift(_ value: Int32) -> Mat.Depth? { value < 0 ? nil : Mat.Depth(lcv_depth(rawValue: value)) }
}

/// The type of a matrix element: the type of one channel and the number of channels.
///
/// C++: `CV_MAKETYPE`, for example `CV_32FC2` for `MatType(.float32, channels: 2)`
public struct MatType: Sendable, Hashable {
  public var depth: Mat.Depth
  public var channels: Int

  public init(_ depth: Mat.Depth, channels: Int = 1) {
    self.depth = depth
    self.channels = channels
  }
  var c: lcv_type { get throws(OpenCVError) { lcv_type(depth: depth.cValue, channels: try channels.c) } }
}
extension MatType: Bridged {
  func lower(_ arena: inout Arena) throws(OpenCVError) -> lcv_type { try c }
  static func lift(_ value: lcv_type) -> MatType { MatType(Mat.Depth(value.depth), channels: Int(value.channels)) }
}

// MARK: Shapes

/// The shape of a matrix or tensor: the size of each dimension and how they are laid out.
///
/// C++: `cv::MatShape`
public struct MatShape: Sendable, Hashable {
  /// The size of each dimension. Empty for a scalar, nil when there is no shape at all.
  public var sizes: [Int]?
  public var layout: DataLayout
  /// The real number of channels in a block layout, otherwise 0.
  public var C: Int

  public init(_ sizes: [Int]?, layout: DataLayout = .unknown, C: Int = 0) {
    self.sizes = sizes
    self.layout = layout
    self.C = C
  }
}
extension MatShape: Bridged {
  func lower(_ arena: inout Arena) throws(OpenCVError) -> lcv_core_MatShape {
    var shape = lcv_core_MatShape()
    shape.dims = -1
    shape.layout = try layout.c
    shape.C = try C.c
    guard let sizes else { return shape }
    guard sizes.count <= 10 else {
      throw OpenCVError(status: lcv_fail_dimensions(sizes.count))
    }
    shape.dims = Int32(sizes.count)
    for (index, size) in sizes.enumerated() {
      let value = try size.c
      withUnsafeMutableBytes(of: &shape.size) { unsafe $0.storeBytes(of: value, toByteOffset: index * 4, as: Int32.self) }
    }
    return shape
  }
  static func lift(_ value: lcv_core_MatShape) -> MatShape {
    guard value.dims >= 0 else { return MatShape(nil, layout: .lift(value.layout), C: Int(value.C)) }
    let sizes = withUnsafeBytes(of: value.size) { bytes in
      (0..<Int(value.dims)).map { unsafe Int(bytes.load(fromByteOffset: $0 * 4, as: Int32.self)) }
    }
    return MatShape(sizes, layout: .lift(value.layout), C: Int(value.C))
  }
}
