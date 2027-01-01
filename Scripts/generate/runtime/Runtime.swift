internal import CLegoCV

/// OpenCV's free functions, constants and nested namespaces.
///
/// A function of the C++ namespace `cv` is a static method here, for example
/// `CV.cvtColor(_:code:)`. A nested namespace such as `cv::fisheye` is an enum inside this one.
/// Classes, structs and enums of `cv` are top-level types with their OpenCV name. The few whose
/// name Swift, Foundation or SwiftUI already uses are in here too, for example `CV.Range`.
public enum CV {}

// MARK: Numbers

private func outOfRange(_ value: some BinaryInteger) -> CVError {
  CVError(code: -211, message: "\(value) is outside the range of the C++ type", function: "")
}

extension Int {
  /// The value as a C++ `int`.
  var c: Int32 {
    get throws(CVError) {
      guard let value = Int32(exactly: self) else { throw outOfRange(self) }
      return value
    }
  }
  /// The value as a C++ `size_t`.
  var size: Int {
    get throws(CVError) {
      guard self >= 0 else { throw outOfRange(self) }
      return self
    }
  }
}

// MARK: Lists

/// A type that can be an element of a list, or a field, in the C layer.
protocol Bridged {
  associatedtype CValue
  /// The C value. It and all memory it points to belong to `arena`.
  func lower(_ arena: inout Arena) throws(CVError) -> CValue
  /// Takes over a C value made by the C layer, and frees its memory.
  static func lift(_ value: CValue) throws(CVError) -> Self
}

/// Memory that only has to live as long as one call into the C layer.
@safe struct Arena {
  private var blocks: [UnsafeMutableRawPointer] = []
  private var owners: [AnyObject] = []

  mutating func allocate<T>(_ type: T.Type, count: Int) -> UnsafeMutablePointer<T> {
    let pointer = UnsafeMutablePointer<T>.allocate(capacity: max(count, 1))
    unsafe blocks.append(UnsafeMutableRawPointer(pointer))
    return unsafe pointer
  }
  /// Keeps an object alive until `end()`.
  mutating func keep(_ owner: AnyObject) { owners.append(owner) }

  mutating func lower<T: Bridged>(_ value: T) throws(CVError) -> T.CValue { try value.lower(&self) }
  /// A pointer to the C value, or nil to get OpenCV's default.
  mutating func lower<T: Bridged>(optional value: T?) throws(CVError) -> UnsafePointer<T.CValue>? {
    guard let value else { return nil }
    let lowered = try value.lower(&self)
    let pointer = unsafe allocate(T.CValue.self, count: 1)
    unsafe pointer.initialize(to: lowered)
    return unsafe UnsafePointer(pointer)
  }

  mutating func end() {
    for unsafe block in unsafe blocks { unsafe block.deallocate() }
    unsafe blocks.removeAll()
    owners.removeAll()
  }
}

extension Array: Bridged where Element: Bridged {
  func lower(_ arena: inout Arena) throws(CVError) -> lcv_array {
    let pointer = unsafe arena.allocate(Element.CValue.self, count: count)
    for index in indices {
      let value = try self[index].lower(&arena)
      unsafe (pointer + index).initialize(to: value)
    }
    return unsafe lcv_array(data: pointer, count: count)
  }
  static func lift(_ value: lcv_array) throws(CVError) -> [Element] {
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

extension String: Bridged {
  func lower(_ arena: inout Arena) throws(CVError) -> lcv_array { try Array(utf8).lower(&arena) }
  static func lift(_ value: lcv_array) throws(CVError) -> String {
    String(decoding: try [UInt8].lift(value), as: UTF8.self)
  }
}

extension Int: Bridged {
  func lower(_ arena: inout Arena) throws(CVError) -> Int32 { try c }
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
  var c: Int32 { get throws(CVError) { try rawValue.c } }
  func lower(_ arena: inout Arena) throws(CVError) -> Int32 { try c }
  static func lift(_ value: Int32) -> Self { Self(rawValue: Int(value)) }
}
extension OpenCVOptions {
  var c: Int32 { get throws(CVError) { try rawValue.c } }
  func lower(_ arena: inout Arena) throws(CVError) -> Int32 { try c }
  static func lift(_ value: Int32) -> Self { Self(rawValue: Int(value)) }
}

// MARK: Matrices

extension Mat {
  /// The handle. It is valid as long as this matrix is not changed or destroyed.
  var handle: OpaquePointer { unsafe storage.raw }

  /// Has to come before every call that writes to the matrix: copies see the old pixels.
  mutating func makeUnique() throws(CVError) {
    guard !isKnownUniquelyReferenced(&storage) else { return }
    var copy: OpaquePointer?
    try unsafe check(lcv_mat_clone(storage.raw, &copy))
    unsafe storage = Storage(raw: copy!)
  }
}
extension Mat: Bridged {
  func lower(_ arena: inout Arena) -> OpaquePointer? {
    arena.keep(storage)
    return unsafe handle
  }
  static func lift(_ value: OpaquePointer?) throws(CVError) -> Mat {
    guard let value = unsafe value else { throw missing("matrix") }
    return unsafe Mat(Storage(raw: value))
  }
}

/// Arguments such as `ddepth`, where -1 means "the same as the input".
extension Mat.Depth? {
  var c: Int32 { self?.rawValue ?? -1 }
}
extension Mat.Depth {
  var c: Int32 { rawValue }
}

/// The type of a matrix element: its depth and the number of channels, for example `CV_32FC2`.
public struct MatType: Sendable, Hashable {
  public var depth: Mat.Depth
  public var channels: Int
  public init(_ depth: Mat.Depth, channels: Int = 1) {
    self.depth = depth
    self.channels = channels
  }
  var c: Int32 {
    get throws(CVError) {
      var type = Int32()
      try unsafe check(lcv_make_type(depth.rawValue, channels.c, &type))
      return type
    }
  }
}

// MARK: Objects

func missing(_ what: String) -> CVError {
  CVError(code: -27, message: "OpenCV returned no \(what)", function: "")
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
  func lower(_ arena: inout Arena) throws(CVError) -> lcv_core_MatShape {
    var shape = lcv_core_MatShape()
    shape.dims = -1
    shape.layout = try layout.c
    shape.C = try C.c
    guard let sizes else { return shape }
    guard sizes.count <= 10 else { throw outOfRange(sizes.count) }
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
