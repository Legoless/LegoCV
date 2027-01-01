internal import CLegoCV

extension Mat {
  // MARK: Single elements

  /// One value. `indices` has one index for every dimension, so an image takes `[row, col]`.
  ///
  /// Throws if an index is out of range or the matrix does not hold elements of type `E`. To visit
  /// many elements, ``withRow(_:as:_:)-(Int,_,_)`` is faster.
  public func element<E: MatElement>(
    at indices: [Int], channel: Int = 0, as type: E.Type = E.self
  ) throws(OpenCVError) -> E {
    let channel = try Int32(checking: channel)
    return try withHandle { handle throws(OpenCVError) in
      var address: UnsafeMutableRawPointer?
      try unsafe check(
        lcv_mat_element(handle, indices, indices.count, channel, E.depth.cValue, MemoryLayout<E>.stride, &address))
      return unsafe load(address!)
    }
  }

  /// Changes one value. See ``element(at:channel:as:)``.
  public mutating func setElement<E: MatElement>(
    _ value: E, at indices: [Int], channel: Int = 0
  ) throws(OpenCVError) {
    let channel = try Int32(checking: channel)
    try withMutableHandle { handle throws(OpenCVError) in
      var address: UnsafeMutableRawPointer?
      try unsafe check(
        lcv_mat_element(handle, indices, indices.count, channel, E.depth.cValue, MemoryLayout<E>.stride, &address))
      unsafe address!.storeBytes(of: value, as: E.self)
    }
  }

  // MARK: Rows

  /// Calls `body` with a row of an image, without its padding. Channels are side by side.
  public func withRow<E: MatElement, R>(
    _ row: Int, as type: E.Type = E.self, _ body: (Span<E>) throws -> R
  ) throws -> R {
    try withRow([row], as: type, body)
  }

  /// Calls `body` with a run along the last dimension. `indices` has an index for every other one.
  public func withRow<E: MatElement, R>(
    _ indices: [Int], as type: E.Type = E.self, _ body: (Span<E>) throws -> R
  ) throws -> R {
    defer { withExtendedLifetime(storage) {} }
    let bytes = try unsafe rowBytes(at: indices, as: type)
    if E.self == Bool.self {
      let values = unsafe bytes.map { $0 != 0 } as! [E]
      return try values.withUnsafeBufferPointer { buffer in try unsafe body(buffer.span) }
    }
    return try unsafe body(UnsafeRawBufferPointer(bytes).assumingMemoryBound(to: E.self).span)
  }

  /// Calls `body` with a row of an image that it can change.
  public mutating func withMutableRow<E: MatElement, R>(
    _ row: Int, as type: E.Type = E.self, _ body: (inout MutableSpan<E>) throws -> R
  ) throws -> R {
    try withMutableRow([row], as: type, body)
  }

  /// Calls `body` with a run along the last dimension that it can change.
  public mutating func withMutableRow<E: MatElement, R>(
    _ indices: [Int], as type: E.Type = E.self, _ body: (inout MutableSpan<E>) throws -> R
  ) throws -> R {
    try makeExclusive()
    defer { withExtendedLifetime(storage) {} }
    let bytes = try unsafe rowBytes(at: indices, as: type)
    if E.self == Bool.self { unsafe makeValidBools(bytes) }
    var span = unsafe bytes.assumingMemoryBound(to: E.self).mutableSpan
    return try body(&span)
  }

  // MARK: Everything

  /// All values as an array without padding, in the order that `init(rows:cols:channels:elements:)`
  /// takes.
  public func elements<E: MatElement>(as type: E.Type = E.self) throws(OpenCVError) -> [E] {
    try withHandle { handle throws(OpenCVError) in
      let count = elementCount
      // With a capacity of 0 the initializer writes to the one shared empty array, which
      // ThreadSanitizer reports when two threads do it at the same time.
      guard count > 0 else {
        try unsafe check(lcv_mat_copy_elements(handle, E.depth.cValue, MemoryLayout<E>.stride, nil, 0))
        return []
      }
      var status: lcv_status = 0
      let result = unsafe [E](unsafeUninitializedCapacity: count) { buffer, initialized in
        unsafe status = lcv_mat_copy_elements(
          handle, E.depth.cValue, MemoryLayout<E>.stride, buffer.baseAddress, count)
        guard status == 0 else { return }
        if E.self == Bool.self {
          unsafe makeValidBools(UnsafeMutableRawBufferPointer(start: buffer.baseAddress, count: count))
        }
        initialized = count
      }
      try check(status)
      return result
    }
  }

  /// Calls `body` with the raw bytes, from the first byte to the last one in use.
  ///
  /// Rows can be padded: row `r` of an image starts at `r * bytesPerRow`. For more dimensions use
  /// ``byteStrides``. Don't keep the pointer after `body` returns.
  public func withUnsafeBytes<R, Failure: Error>(
    _ body: (UnsafeRawBufferPointer) throws(Failure) -> R
  ) throws(Failure) -> R {
    try withHandle { handle throws(Failure) in
      try unsafe body(UnsafeRawBufferPointer(start: lcv_mat_data(handle), count: lcv_mat_byte_count(handle)))
    }
  }

  /// Calls `body` with the raw bytes, which it can change, and the distance between rows.
  ///
  /// Shared pixels are copied first. A copy has no padding, so use the distance that `body` gets and
  /// not ``bytesPerRow`` from before the call. Throws ``OpenCVError`` if memory runs out.
  public mutating func withUnsafeMutableBytes<R>(
    _ body: (_ bytes: UnsafeMutableRawBufferPointer, _ bytesPerRow: Int) throws -> R
  ) throws -> R {
    try makeExclusive()
    defer { withExtendedLifetime(storage) {} }
    let handle = unsafe storage.handle
    return try unsafe body(
      UnsafeMutableRawBufferPointer(start: lcv_mat_data(handle), count: lcv_mat_byte_count(handle)),
      lcv_mat_bytes_per_row(handle))
  }

  // MARK: Helpers

  /// Keep the row untyped until any nonzero byte has been normalized for Swift Bool.
  /// The caller keeps `storage` alive while it uses the result.
  @unsafe
  private func rowBytes<E: MatElement>(
    at indices: [Int], as type: E.Type
  ) throws(OpenCVError) -> UnsafeMutableRawBufferPointer {
    var address: UnsafeMutableRawPointer?
    var count = 0
    try unsafe check(
      lcv_mat_row(
        storage.handle, indices, indices.count, E.depth.cValue, MemoryLayout<E>.stride, &address, &count))
    return unsafe UnsafeMutableRawBufferPointer(start: address, count: count * MemoryLayout<E>.stride)
  }
}

// OpenCV takes any byte but 0 as true, while a Swift `Bool` has to be 0 or 1.

@unsafe
private func load<E: MatElement>(_ address: UnsafeRawPointer) -> E {
  if E.self == Bool.self { return unsafe (address.load(as: UInt8.self) != 0) as! E }
  return unsafe address.load(as: E.self)
}

@unsafe
private func makeValidBools(_ bytes: UnsafeMutableRawBufferPointer) {
  for i in bytes.indices { unsafe bytes[i] = bytes[i] == 0 ? 0 : 1 }
}
