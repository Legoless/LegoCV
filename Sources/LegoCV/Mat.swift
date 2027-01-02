internal import CLegoCV

/// An image or matrix with any number of channels and up to ten dimensions, like `cv::Mat`.
///
/// `Mat` is a value. Assigning it, taking a ``region(rows:cols:)`` and reshaping it are cheap,
/// because the pixels are shared. The first write to shared pixels copies them, so changing one
/// value never changes another: not the original, not a region of it, and not wrapped memory.
///
/// A matrix can be sent to other tasks. They can read it at the same time.
public struct Mat: @unchecked Sendable {
  // Safe to send: shared storage and shared pixels are only ever read. Swift writes only after
  // makeExclusive(), and OpenCV objects never write to pixels that a value can see, because of the
  // rules for C calls below.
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
  public init(rows: Int, cols: Int, depth: Depth = .uint8, channels: Int = 1) throws(OpenCVError) {
    try self.init(shape: [rows, cols], depth: depth, channels: channels)
  }

  /// A matrix with any number of dimensions, filled with zeros. An empty shape makes a single element.
  public init(shape: [Int], depth: Depth = .uint8, channels: Int = 1) throws(OpenCVError) {
    let channels = try Int32(checking: channels)
    self = try Mat.make { out in
      unsafe lcv_mat_new(shape, shape.count, depth.cValue, channels, nil, 0, 0, &out)
    }
  }

  /// A copy of an array that holds the rows one after another, with the channels of each element
  /// side by side. Throws if the count is not `rows * cols * channels`.
  public init<E: MatElement>(rows: Int, cols: Int, channels: Int = 1, elements: [E]) throws(OpenCVError) {
    try self.init(shape: [rows, cols], channels: channels, elements: elements)
  }

  /// A copy of an array. The last dimension changes fastest.
  public init<E: MatElement>(shape: [Int], channels: Int = 1, elements: [E]) throws(OpenCVError) {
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
  ) throws(OpenCVError) {
    let channelCount = try Int32(checking: channels)
    let packed = cols.multipliedReportingOverflow(by: Int(channelCount) * depth.byteCount)
    let stride = bytesPerRow ?? (packed.overflow ? -1 : packed.partialValue)
    let context = unsafe Unmanaged<AnyObject>.passRetained(owner)
    do throws(OpenCVError) {
      self = try Mat.makeView { out in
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
  public func region(rows: Range<Int>, cols: Range<Int>) throws(OpenCVError) -> Mat {
    try region([rows, cols])
  }

  /// Writes the result of `body` back into this image, like `cv::Mat::operator()(cv::Rect)`.
  ///
  /// The region starts with the current pixels. It can be an `into:` destination, and values
  /// that escape the closure stay independent. If the closure throws or changes the region's
  /// size, depth or channel count, the image stays unchanged.
  public mutating func withMutableRegion<R>(
    rows: Range<Int>, cols: Range<Int>, _ body: (inout Mat) throws -> R
  ) throws -> R {
    var part = try region(rows: rows, cols: cols)
    let result: R
    do {
      // Drop the original view before making the parent exclusive. An unchanged view needs no write.
      let original = part
      result = try body(&part)
      guard part.storage !== original.storage else { return result }
      try original.withHandle { expected throws(OpenCVError) in
        try part.withHandle { source throws(OpenCVError) in
          try unsafe check(lcv_mat_check_region(expected, source))
        }
      }
    }
    if part.isEmpty { return result }
    try withMutableHandle { image throws(OpenCVError) in
      try part.withHandle { source throws(OpenCVError) in
        try unsafe check(lcv_mat_write_region(image, rows.lowerBound, cols.lowerBound, source))
      }
    }
    return result
  }

  /// Part of a matrix, with one range for every dimension. See ``region(rows:cols:)``.
  public func region(_ ranges: [Range<Int>]) throws(OpenCVError) -> Mat {
    let starts = ranges.map(\.lowerBound)
    let ends = ranges.map(\.upperBound)
    return try withHandle { handle throws(OpenCVError) in
      try Mat.makeView { unsafe lcv_mat_region(handle, starts, ends, ranges.count, &$0) }
    }
  }

  /// The same elements in the same order with another shape, like `cv::Mat::reshape`.
  ///
  /// Shares the pixels if the rows have no padding, and copies them otherwise.
  /// - Parameter channels: The new number of channels, or `nil` to keep it.
  public func reshaped(to shape: [Int], channels: Int? = nil) throws(OpenCVError) -> Mat {
    let channels = try Int32(checking: channels ?? self.channels)
    return try withHandle { handle throws(OpenCVError) in
      try Mat.makeView { unsafe lcv_mat_reshape(handle, shape, shape.count, channels, &$0) }
    }
  }

  /// A copy with its own pixels and no padding, like `cv::Mat::clone`.
  public func copy() throws(OpenCVError) -> Mat {
    try withHandle { handle throws(OpenCVError) in try Mat.make { unsafe lcv_mat_clone(handle, &$0) } }
  }
}

// MARK: - For functions that call C

// Every wrapper, generated or not, passes matrices to C through these functions:
//
//   ordinary function input     try src.withHandle { ... }
//   method, constructor or
//   factory input               try src.withArgumentHandle("KalmanFilter.correct", keeping: ...) { ... }
//   new output                  try Mat.output { ... }
//   reused output (`into:`)     try dst.withOutputHandle { ... }
//   result that keeps content   try dst.withUpdatedHandle { ... }, or withZeroedHandle
//   in and out                  try image.withMutableHandle { ... }
//   returned handle             try Mat.make { ... }, or Mat.makeView for regions and the like
//   vectors                     try mats.withHandles { ... }, mats.withArgumentHandles(...),
//                               Mat.makeArray { ... }
//
// The rules they enforce, so that OpenCV never changes a value that nobody wrote to in Swift:
//
// - Swift writes only to pixels that nothing else shares. See makeExclusive().
// - A matrix that a function or method returns or fills gets its own pixels if anything else, such
//   as an OpenCV object, still shares them after the call. So does an in-out matrix. If the call
//   or the copy fails, the destination may be empty.
// - A property getter returns a matrix of its own through `Mat.make`. A setter passes its value
//   with `keeping: .writing`, so the object stores a copy.
// - Methods, constructors and factories may keep a matrix. Use `keeping: .reading` for read-only
//   retention and `.writing` if the object may write to it. With the default `.no`, tests fail
//   if the object keeps the argument.
// - Nest withOutputHandle inside withArgumentHandle. This lets outputs detach before the check
//   counts references, so a temporary output alias doesn't look like a retained argument.
// - The same rules apply to vectors. For an in-out std::vector<cv::Mat>, clone shared matrices
//   before the call and detach shared results afterwards. The generator uses lcv::copies and
//   Mat.makeArray for this.
//
// The functions are marked safe because they keep the handle valid. Using it in `body` still takes
// `unsafe`. C functions report errors through a status, which `body` passes to `check(_:)`.
extension Mat {
  /// The handle for reading. It is valid until `body` returns.
  @safe @inline(__always)
  func withHandle<R, Failure: Error>(_ body: (OpaquePointer) throws(Failure) -> R) throws(Failure) -> R {
    defer { withExtendedLifetime(storage) {} }
    return try unsafe body(storage.handle)
  }

  /// How a method, constructor or factory treats a matrix argument.
  enum Keeping: Sendable {
    /// It doesn't keep the matrix. If it does, a test with `keptArgumentHandler` set fails.
    case no
    /// It keeps the matrix but only reads it.
    case reading
    /// It keeps the matrix and may write to it later, so it gets a copy.
    case writing
  }

  /// Called with the function's name when an object keeps an argument passed with `keeping: .no`, or
  /// writes to it. Tests set it; otherwise nothing checks.
  @TaskLocal static var keptArgumentHandler: (@Sendable (String) -> Void)?

  /// A matrix argument that an OpenCV object may keep. Wrap the output handles inside this call.
  ///
  /// - Parameter function: The method's name for reports, for example `KalmanFilter.correct`.
  @safe func withArgumentHandle<R>(
    _ function: String, keeping: Keeping = .no, _ body: (OpaquePointer) throws(OpenCVError) -> R
  ) throws(OpenCVError) -> R {
    switch keeping {
    case .writing: return try copy().withHandle(body)
    case .reading: return try withHandle(body)
    case .no:
      guard let report = Mat.keptArgumentHandler else { return try withHandle(body) }
      // Replacing a reference to the same pixels would leave the original count unchanged.
      let (argument, before) = (try copy(), try copy())
      defer { argument.checkUnused(before, by: function, report) }
      return try argument.withHandle(body)
    }
  }

  /// Reports a call that kept this argument, or changed it from `before`. Both have no padding.
  fileprivate func checkUnused(_ before: Mat, by function: String, _ report: (String) -> Void) {
    if withHandle({ unsafe lcv_mat_share_count($0) > 1 }) { report(function) }
    let same = unsafe withUnsafeBytes { now in unsafe before.withUnsafeBytes { unsafe now.elementsEqual($0) } }
    if !same || shape != before.shape || depth != before.depth || channels != before.channels {
      report(function + " (wrote to its input)")
    }
  }

  /// A new matrix that `body` fills.
  @safe static func output(_ body: (OpaquePointer) throws(OpenCVError) -> Void) throws(OpenCVError) -> Mat {
    try output(body).0
  }

  /// A new matrix and the other results of the call, for example another `Mat.output`.
  @safe static func output<R>(_ body: (OpaquePointer) throws(OpenCVError) -> R) throws(OpenCVError) -> (Mat, R) {
    var result = Mat()
    let other = try result.withOutputHandle(body)
    return (result, other)
  }

  /// The handle for a result that replaces this value. OpenCV sees an empty matrix, so the result
  /// is the same as in a new one. A destination with at least two dimensions can reuse its entire
  /// allocation for the same byte count if nothing else shares it. An input keeps its old pixels
  /// even when `self` is also the destination.
  ///
  /// If `body` throws, this value may be empty, but it is still a valid matrix.
  @safe mutating func withOutputHandle<R>(_ body: (OpaquePointer) throws(OpenCVError) -> R) throws(OpenCVError) -> R {
    guard isKnownUniquelyReferenced(&storage) else {
      var fresh = Mat()
      let result = try fresh.withOutputHandle(body)
      self = fresh
      return result
    }
    return try withExclusiveResult { handle throws(OpenCVError) in
      try unsafe check(lcv_mat_begin_output(handle))
      defer { unsafe lcv_mat_end_output(handle) }
      return try unsafe body(handle)
    }
  }

  /// The handle for a result that OpenCV may write only in part, for example inside a mask. The rest
  /// keeps this value's content if the shape and type fit, and is 0 otherwise.
  @safe mutating func withUpdatedHandle<R>(
    dryRun: Bool = false,
    _ body: (OpaquePointer) throws(OpenCVError) -> R
  ) throws(OpenCVError) -> R {
    try withMutableHandle(dryRun: dryRun) { handle throws(OpenCVError) in
      unsafe lcv_mat_begin_update(handle)
      defer { unsafe lcv_mat_end_update(handle) }
      return try unsafe body(handle)
    }
  }

  /// The handle for a result that OpenCV may leave partly unwritten by mistake, where neither the old
  /// content nor uninitialized memory means anything. Those elements are 0.
  @safe mutating func withZeroedHandle<R>(
    _ body: (OpaquePointer) throws(OpenCVError) -> R
  ) throws(OpenCVError) -> R {
    self = Mat()
    return try withUpdatedHandle(body)
  }

  /// The handle for changing the pixels, which are copied first if they are shared, and again
  /// afterwards if an OpenCV object kept them.
  @safe mutating func withMutableHandle<R>(
    dryRun: Bool = false, _ body: (OpaquePointer) throws(OpenCVError) -> R
  ) throws(OpenCVError) -> R {
    if dryRun {
      // OpenCV can still check the destination size and type. Keep a shared region's original stride.
      var temporary = self
      return try temporary.withMutableHandle(body)
    }
    try makeExclusive()
    return try withExclusiveResult(body)
  }

  /// OpenCV can keep or return an alias even when the call or the final clone throws.
  @safe private mutating func withExclusiveResult<R>(
    _ body: (OpaquePointer) throws(OpenCVError) -> R
  ) throws(OpenCVError) -> R {
    do throws(OpenCVError) {
      let result = try withHandle(body)
      try makeExclusive()
      return result
    } catch {
      if isExclusive() { withHandle { unsafe lcv_mat_discard_unallocated($0) } } else { self = Mat() }
      throw error
    }
  }

  /// Takes ownership of a handle that a C function returns. The matrix gets pixels of its own if
  /// anything else still shares them, for example the object that returned it.
  /// An OpenCV region that still owns its larger image can expose surrounding pixels to filters.
  /// Use ``copy()`` to isolate it. Regions made with ``region(rows:cols:)`` are already isolated.
  @safe static func make(_ body: (inout OpaquePointer?) -> lcv_status) throws(OpenCVError) -> Mat {
    let result = try makeView(body)
    try result.withHandle { handle throws(OpenCVError) in try unsafe check(lcv_mat_make_exclusive(handle)) }
    return result
  }

  /// Takes ownership of a handle that may share pixels with other values: a region, a reshaped
  /// matrix or wrapped memory. Never for a matrix that an OpenCV object may change.
  @safe static func makeView(_ body: (inout OpaquePointer?) -> lcv_status) throws(OpenCVError) -> Mat {
    var handle: OpaquePointer?
    try unsafe check(body(&handle))
    return unsafe Mat(storage: Storage(handle!))  // C functions set it whenever they return 0.
  }

  /// Takes ownership of the handles in an array that a C function returns. Each matrix gets pixels
  /// of its own, as with ``make(_:)``.
  @safe static func makeArray(
    _ body: (inout UnsafeMutablePointer<OpaquePointer?>?, inout Int) -> lcv_status
  ) throws(OpenCVError) -> [Mat] {
    var items: UnsafeMutablePointer<OpaquePointer?>?
    var count = 0
    try unsafe check(body(&items, &count))
    defer { unsafe lcv_free(items) }
    // Every handle belongs to a value before anything can throw.
    let result = unsafe UnsafeBufferPointer(start: items, count: count).map { unsafe Mat(storage: Storage($0!)) }
    for mat in result {
      try mat.withHandle { handle throws(OpenCVError) in try unsafe check(lcv_mat_make_exclusive(handle)) }
    }
    return result
  }

  private init(storage: Storage) { self.storage = storage }

  /// Two things can be shared: the Swift object between copies of a value, and the pixels between
  /// handles, such as an image and its regions. Writing is allowed only if neither is.
  private mutating func isExclusive() -> Bool {
    isKnownUniquelyReferenced(&storage) && withHandle { unsafe lcv_mat_is_exclusive($0) }
  }

  mutating func makeExclusive() throws(OpenCVError) {
    if isKnownUniquelyReferenced(&storage) {
      try withHandle { handle throws(OpenCVError) in try unsafe check(lcv_mat_make_exclusive(handle)) }
    } else {
      self = try copy()
    }
  }
}

extension Array where Element == Mat {
  /// The handles of an input vector, valid until `body` returns.
  @safe func withHandles<R>(
    _ body: (UnsafePointer<OpaquePointer?>?, Int) throws(OpenCVError) -> R
  ) throws(OpenCVError) -> R {
    defer { withExtendedLifetime(self) {} }
    let handles: [OpaquePointer?] = unsafe map { unsafe $0.storage.handle }
    return try handles.withUnsafeBufferPointer { buffer throws(OpenCVError) in
      try unsafe body(buffer.baseAddress, buffer.count)
    }
  }

  /// The handles of a vector argument to a method, constructor or factory. See
  /// ``Mat/withArgumentHandle(_:keeping:_:)``, which applies to every matrix.
  @safe func withArgumentHandles<R>(
    _ function: String, keeping: Mat.Keeping = .no,
    _ body: (UnsafePointer<OpaquePointer?>?, Int) throws(OpenCVError) -> R
  ) throws(OpenCVError) -> R {
    switch keeping {
    case .writing:
      let copies = try map { mat throws(OpenCVError) in try mat.copy() }
      return try copies.withHandles(body)
    case .reading: return try withHandles(body)
    case .no:
      guard let report = Mat.keptArgumentHandler else { return try withHandles(body) }
      let copies = try map { mat throws(OpenCVError) in (try mat.copy(), try mat.copy()) }
      defer {
        var reports: [String] = []
        for (argument, before) in copies { argument.checkUnused(before, by: function) { reports.append($0) } }
        for name in Set(reports).sorted() { report(name) }
      }
      return try copies.map(\.0).withHandles(body)
    }
  }
}
