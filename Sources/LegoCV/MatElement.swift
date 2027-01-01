internal import CLegoCV

extension Mat {
  /// The type of one channel of an element. OpenCV calls it the depth.
  public enum Depth: Sendable, CaseIterable {
    case uint8, int8, uint16, int16, uint32, int32, uint64, int64
    case float16, bfloat16, float32, float64
    case bool
    /// 8-bit floating point without infinities. There is no Swift type for it, so use the raw bytes.
    case float8E4M3FN
    /// 8-bit floating point without infinities or negative zero. Use the raw bytes.
    case float8E4M3FNUZ

    /// The size of one channel in bytes.
    public var byteCount: Int { lcv_depth_size(cValue) }

    var cValue: lcv_depth {
      switch self {
      case .uint8: LCV_DEPTH_UINT8
      case .int8: LCV_DEPTH_INT8
      case .uint16: LCV_DEPTH_UINT16
      case .int16: LCV_DEPTH_INT16
      case .uint32: LCV_DEPTH_UINT32
      case .int32: LCV_DEPTH_INT32
      case .uint64: LCV_DEPTH_UINT64
      case .int64: LCV_DEPTH_INT64
      case .float16: LCV_DEPTH_FLOAT16
      case .bfloat16: LCV_DEPTH_BFLOAT16
      case .float32: LCV_DEPTH_FLOAT32
      case .float64: LCV_DEPTH_FLOAT64
      case .bool: LCV_DEPTH_BOOL
      case .float8E4M3FN: LCV_DEPTH_FLOAT8_E4M3FN
      case .float8E4M3FNUZ: LCV_DEPTH_FLOAT8_E4M3FNUZ
      }
    }

    init(_ value: lcv_depth) {
      switch value {
      case LCV_DEPTH_UINT8: self = .uint8
      case LCV_DEPTH_INT8: self = .int8
      case LCV_DEPTH_UINT16: self = .uint16
      case LCV_DEPTH_INT16: self = .int16
      case LCV_DEPTH_UINT32: self = .uint32
      case LCV_DEPTH_INT32: self = .int32
      case LCV_DEPTH_UINT64: self = .uint64
      case LCV_DEPTH_INT64: self = .int64
      case LCV_DEPTH_FLOAT16: self = .float16
      case LCV_DEPTH_BFLOAT16: self = .bfloat16
      case LCV_DEPTH_FLOAT32: self = .float32
      case LCV_DEPTH_FLOAT64: self = .float64
      case LCV_DEPTH_BOOL: self = .bool
      case LCV_DEPTH_FLOAT8_E4M3FN: self = .float8E4M3FN
      case LCV_DEPTH_FLOAT8_E4M3FNUZ: self = .float8E4M3FNUZ
      default: fatalError("CLegoCV returned an unknown depth")  // Its table is checked at compile time.
      }
    }
  }
}

/// A channel type supported by ``Mat``. Only LegoCV can supply the mapping for a type.
public protocol MatElement: BitwiseCopyable, Sendable {
  /// The OpenCV type that can safely be read as `Self`.
  static var matElementType: MatElementType<Self> { get }
}

/// A mapping between a Swift type and an OpenCV depth. The initializer is private to this file
/// and the type parameter prevents a client from using another type's mapping.
public struct MatElementType<Element: MatElement>: Sendable {
  fileprivate let depth: Mat.Depth
}

extension MatElement {
  /// The OpenCV depth of this channel type.
  public static var depth: Mat.Depth { matElementType.depth }
}

extension UInt8: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .uint8) } }
extension Int8: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .int8) } }
extension UInt16: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .uint16) } }
extension Int16: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .int16) } }
extension UInt32: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .uint32) } }
extension Int32: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .int32) } }
extension UInt64: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .uint64) } }
extension Int64: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .int64) } }
extension BFloat16: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .bfloat16) } }
extension Float: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .float32) } }
extension Double: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .float64) } }
extension Bool: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .bool) } }

// Swift has no Float16 on Intel Macs.
#if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
extension Float16: MatElement { public static var matElementType: MatElementType<Self> { .init(depth: .float16) } }
#endif

/// A 16-bit float with the range of `Float` and 8 bits of precision, like `cv::bfloat`.
public struct BFloat16: BitwiseCopyable, Sendable {
  public var bitPattern: UInt16

  public init(bitPattern: UInt16) { self.bitPattern = bitPattern }

  /// Rounds to the nearest value as `cv::bfloat` does: halfway cases go away from zero.
  public init(_ value: Float) {
    let bits = value.bitPattern
    // Largest magnitude that does not round up to infinity. NaN is above it and stays NaN.
    let rounds = bits & 0x7fff_ffff <= 0x7f7f_7fff
    bitPattern = UInt16((bits &+ (rounds ? 0x8000 : 0)) >> 16)
  }
}

extension Float {
  /// Exact: every `BFloat16` is also a `Float`.
  public init(_ value: BFloat16) { self.init(bitPattern: UInt32(value.bitPattern) << 16) }
}
