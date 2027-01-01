internal import CLegoCV

/// An image or matrix with any number of channels and up to ten dimensions, like `cv::Mat`.
///
/// `Mat` is a value. Assigning it, taking a ``region(rows:cols:)`` and reshaping it are cheap,
/// because the pixels are shared. The first write to shared pixels copies them, so changing one
/// value never changes another: not the original, not a region of it, and not wrapped memory.
///
/// A matrix can be sent to other tasks. They can read it at the same time.
public struct Mat: @unchecked Sendable {
  // Safe to send: shared storage and shared pixels are only ever read. See makeExclusive().
  var storage: Storage

  /// Owns one C handle. Several handles can share pixels, for example an image and its regions.
  @safe final class Storage {
    let handle: OpaquePointer
    init(_ handle: OpaquePointer) { unsafe self.handle = handle }
    deinit { unsafe lcv_mat_free(handle) }
  }

  /// An empty matrix without dimensions.
  public init() {
    guard let handle = unsafe lcv_mat_new_empty() else { fatalError("Out of memory") }
    unsafe storage = Storage(handle)
  }

  /// An image or matrix filled with zeros.
  public init(rows: Int, cols: Int, depth: Depth = .uint8, channels: Int = 1) throws(CVError) {
    try self.init(shape: [rows, cols], depth: depth, channels: channels)
  }

  /// A matrix with any number of dimensions, filled with zeros. An empty shape makes a single element.
  public init(shape: [Int], depth: Depth = .uint8, channels: Int = 1) throws(CVError) {
    let channels = try Int32(checking: channels)
    self = try Mat.make { out in
      unsafe lcv_mat_new(shape, shape.count, depth.cValue, channels, nil, 0, 0, &out)
    }
  }

  /// A copy of an array that holds the rows one after another, with the channels of each element
  /// side by side. Throws if the count is not `rows * cols * channels`.
  public init<E: MatElement>(rows: Int, cols: Int, channels: Int = 1, elements: [E]) throws(CVError) {
    try self.init(shape: [rows, cols], channels: channels, elements: elements)
  }

  /// A copy of an array. The last dimension changes fastest.
  public init<E: MatElement>(shape: [Int], channels: Int = 1, elements: [E]) throws(CVError) {
    let channels = try Int32(checking: channels)
    self = try Mat.make { out in
      unsafe lcv_mat_new(
        shape, shape.count, E.depth.cValue, channels, elements, elements.count, MemoryLayout<E>.stride, &out)
    }
  }

  /// Uses memory that belongs to something else, for example a camera frame, without copying it.
  ///
  /// The matrix keeps `owner` alive until the last matrix that shares the memory is gone, which can
  /// happen on any thread. To unlock or free the memory, do it in the owner's `deinit`. LegoCV only
  /// reads the memory: writing to the matrix copies the pixels first.
  ///
  /// This is unsafe, because you have to make sure that the memory stays valid as long as `owner`
  /// lives and that nothing changes it in that time.
  ///
  /// - Parameters:
  ///   - bytes: The pixels, aligned for their element type.
  ///   - bytesPerRow: The distance between rows, if they are padded.
  @unsafe
  public init(
    wrapping bytes: UnsafeRawBufferPointer, rows: Int, cols: Int, depth: Depth = .uint8, channels: Int = 1,
    bytesPerRow: Int? = nil, owner: any AnyObject & Sendable
  ) throws(CVError) {
    let channelCount = try Int32(checking: channels)
    let packed = cols.multipliedReportingOverflow(by: Int(channelCount) * depth.byteCount)
    let stride = bytesPerRow ?? (packed.overflow ? -1 : packed.partialValue)
    let context = unsafe Unmanaged<AnyObject>.passRetained(owner)
    do throws(CVError) {
      self = try Mat.make { out in
        unsafe lcv_mat_new_wrapping(
          bytes.baseAddress, bytes.count, rows, cols, depth.cValue, channelCount, stride, context.toOpaque(),
          { unsafe Unmanaged<AnyObject>.fromOpaque($0!).release() }, &out)
      }
    } catch {
      unsafe context.release()
      throw error
    }
  }

  // MARK: Properties

  /// The number of rows, or -1 if there are more than two dimensions, as in OpenCV.
  public var rows: Int { withHandle { unsafe Int(lcv_mat_rows($0)) } }
  /// The number of columns, or -1 if there are more than two dimensions, as in OpenCV.
  public var cols: Int { withHandle { unsafe Int(lcv_mat_cols($0)) } }
  /// The size of every dimension. An image has `[rows, cols]`.
  public var shape: [Int] {
    withHandle { handle in unsafe (0..<lcv_mat_dims(handle)).map { unsafe lcv_mat_size(handle, $0) } }
  }
  /// The type of one channel.
  public var depth: Depth { withHandle { unsafe Depth(lcv_mat_depth($0)) } }
  public var channels: Int { withHandle { unsafe Int(lcv_mat_channels($0)) } }
  public var isEmpty: Bool { elementCount == 0 }
  /// The number of values, counting every channel.
  public var elementCount: Int { withHandle { unsafe lcv_mat_element_count($0) } }
  /// The distance from one row to the next in bytes. It is larger than a row if rows are padded.
  public var bytesPerRow: Int { withHandle { unsafe lcv_mat_bytes_per_row($0) } }
  /// The distance in bytes between neighbours along every dimension.
  public var byteStrides: [Int] {
    withHandle { handle in unsafe (0..<lcv_mat_dims(handle)).map { unsafe lcv_mat_stride(handle, $0) } }
  }

  // MARK: Views and copies

  /// Part of an image, without copying it.
  ///
  /// The region is a value of its own: writing to it or to the original copies the pixels first.
  /// It behaves like a separate image, so filters don't see the pixels around it. In C++ that
  /// needs `cv::BORDER_ISOLATED`. A region keeps the whole original in memory; use ``copy()`` to
  /// keep only its pixels.
  public func region(rows: Range<Int>, cols: Range<Int>) throws(CVError) -> Mat {
    try region([rows, cols])
  }

  /// Part of a matrix, with one range for every dimension. See ``region(rows:cols:)``.
  public func region(_ ranges: [Range<Int>]) throws(CVError) -> Mat {
    let starts = ranges.map(\.lowerBound)
    let ends = ranges.map(\.upperBound)
    return try withHandle { handle throws(CVError) in
      try Mat.make { unsafe lcv_mat_region(handle, starts, ends, ranges.count, &$0) }
    }
  }

  /// The same elements in the same order with another shape, like `cv::Mat::reshape`.
  ///
  /// Shares the pixels if the rows have no padding, and copies them otherwise.
  /// - Parameter channels: The new number of channels, or `nil` to keep it.
  public func reshaped(to shape: [Int], channels: Int? = nil) throws(CVError) -> Mat {
    let channels = try Int32(checking: channels ?? self.channels)
    return try withHandle { handle throws(CVError) in
      try Mat.make { unsafe lcv_mat_reshape(handle, shape, shape.count, channels, &$0) }
    }
  }

  /// A copy with its own pixels and no padding, like `cv::Mat::clone`.
  public func copy() throws(CVError) -> Mat {
    try withHandle { handle throws(CVError) in try Mat.make { unsafe lcv_mat_clone(handle, &$0) } }
  }
}

// MARK: - For functions that call C

// Every wrapper, generated or not, passes matrices to C through these functions:
//
//   input          try src.withHandle { ... }
//   new output     try Mat.output { ... }
//   reused output  try dst.withOutputHandle { ... }
//   in and out     try image.withMutableHandle { ... }
//
// They are marked safe because they keep the handle valid. Using it in `body` still takes `unsafe`.
extension Mat {
  /// The handle for reading. It is valid until `body` returns.
  @safe @inline(__always)
  func withHandle<R, Failure: Error>(_ body: (OpaquePointer) throws(Failure) -> R) throws(Failure) -> R {
    defer { withExtendedLifetime(storage) {} }
    return try unsafe body(storage.handle)
  }

  /// A new matrix that `body` fills.
  @safe static func output(_ body: (OpaquePointer) -> lcv_status) throws(CVError) -> Mat {
    let result = Mat()
    try result.withHandle { handle throws(CVError) in try unsafe check(body(handle)) }
    return result
  }

  /// The handle for a result that replaces this value. The pixels are reused if nothing else
  /// shares them and OpenCV finds that the shape and type fit. Otherwise the result gets new ones.
  /// So `self` can also be an input: the input shares the old pixels, which stay as they are.
  @safe mutating func withOutputHandle(_ body: (OpaquePointer) -> lcv_status) throws(CVError) {
    guard isExclusive() else {
      self = try Mat.output(body)
      return
    }
    try withHandle { handle throws(CVError) in try unsafe check(body(handle)) }
  }

  /// The handle for changing the pixels, which are copied first if they are shared.
  @safe mutating func withMutableHandle<R>(_ body: (OpaquePointer) throws(CVError) -> R) throws(CVError) -> R {
    try makeExclusive()
    return try withHandle(body)
  }

  /// Takes ownership of the handle that a C function returns.
  @safe static func make(_ body: (inout OpaquePointer?) -> lcv_status) throws(CVError) -> Mat {
    var handle: OpaquePointer?
    try unsafe check(body(&handle))
    return unsafe Mat(storage: Storage(handle!))  // C functions set it whenever they return 0.
  }

  private init(storage: Storage) { self.storage = storage }

  /// Two things can be shared: the Swift object between copies of a value, and the pixels between
  /// handles, such as an image and its regions. Writing is allowed only if neither is.
  private mutating func isExclusive() -> Bool {
    isKnownUniquelyReferenced(&storage) && withHandle { unsafe lcv_mat_is_exclusive($0) }
  }

  mutating func makeExclusive() throws(CVError) {
    if isKnownUniquelyReferenced(&storage) {
      try withHandle { handle throws(CVError) in try unsafe check(lcv_mat_make_exclusive(handle)) }
    } else {
      self = try copy()
    }
  }
}
