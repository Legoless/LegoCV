#if canImport(CoreVideo) && canImport(CoreMedia) && canImport(Accelerate)
internal import Accelerate
import CoreMedia
import CoreVideo

extension Mat {
  /// Copies 8-bit gray, BGRA, RGBA or bi-planar 4:2:0. Defaults to gray for one component and BGRA
  /// for colour. Display P3 and camera frames keep their RGB values without conversion to sRGB.
  /// Tagged premultiplied alpha becomes straight. Untagged alpha is assumed straight, although
  /// Core Image can render premultiplied pixels without a tag.
  ///
  /// 4:2:0 requires even dimensions and BT.601 or BT.709. Each chroma pair repeats over a 2×2 block
  /// without interpolation, ignoring the chroma position tag. `.gray` is computed from BGR and can
  /// differ from Y. For much faster access to Y, use ``planes(unsafelyWrapping:)``.
  public init(copying buffer: CVPixelBuffer, layout: PixelLayout? = nil) throws(OpenCVError) {
    self = try imageOperation { () throws(OpenCVError) in
      let format = try BufferFormat(CVPixelBufferGetPixelFormatType(buffer))
      switch format {
      case .packed(let source):
        let target = layout ?? (source == .gray ? .gray : .bgra)
        let wrapped = try ReadLock(buffer).wrap(channels: source.channels)
        if source != .gray, try premultiplied(buffer) {
          let straight = try unsafe Mat(width: wrapped.cols, height: wrapped.rows, layout: source) {
            dst throws(OpenCVError) in
            try unsafe wrapped.withImageBuffer { src throws(OpenCVError) in
              try unsafe checkImage(vImageUnpremultiplyData_RGBA8888(&src, &dst, 0))
            }
          }
          return try straight.pixels(from: source, to: target)
        } else {
          return try source == target ? wrapped.copy() : wrapped.pixels(from: source, to: target)
        }
      case .biPlanar:
        let lock = try ReadLock(buffer)
        defer { withExtendedLifetime(lock) {} }
        var planes = try unsafe CameraPlanes(locked: buffer)
        let bgra = try unsafe planes.bgra()
        return try bgra.pixels(from: .bgra, to: layout ?? .bgra)
      }
    }
  }

  /// Borrows packed pixels in their native order (gray, BGRA or RGBA), including the original
  /// alpha encoding. Never modify the buffer while any matrix shares it. A write to the matrix
  /// makes a copy. Use ``planes(unsafelyWrapping:)`` for a bi-planar buffer. For 32RGBA, pass `.rgba`
  /// when exporting. Copy instead to normalize premultiplied alpha.
  @unsafe
  public init(unsafelyWrapping buffer: CVPixelBuffer) throws(OpenCVError) {
    self = try imageOperation { () throws(OpenCVError) in
      guard case .packed(let layout) = try BufferFormat(CVPixelBufferGetPixelFormatType(buffer)) else {
        throw imageError("Use Mat.planes(unsafelyWrapping:) for a bi-planar pixel buffer")
      }
      return try ReadLock(buffer).wrap(channels: layout.channels)
    }
  }

  /// Borrows the raw Y and interleaved CbCr planes of a 420f or 420v buffer under one read lock.
  /// Never modify the buffer while either plane or a view of it is alive.
  @unsafe
  public static func planes(unsafelyWrapping buffer: CVPixelBuffer) throws(OpenCVError) -> (luma: Mat, chroma: Mat) {
    try imageOperation { () throws(OpenCVError) in
      guard case .biPlanar = try BufferFormat(CVPixelBufferGetPixelFormatType(buffer)) else {
        throw imageError("Expected a bi-planar 8-bit 4:2:0 pixel buffer")
      }
      let lock = try ReadLock(buffer)
      return try (lock.wrap(plane: 0, channels: 1), lock.wrap(plane: 1, channels: 2))
    }
  }

  /// Copies into an IOSurface-backed buffer, defaulting to one-component 8-bit for gray and
  /// 32BGRA for colour. Also accepts 32RGBA where registered, 420f and 420v. New 4:2:0 buffers
  /// use BT.709 and require even dimensions.
  public func pixelBuffer(layout: PixelLayout? = nil, pixelFormat: OSType? = nil) throws(OpenCVError) -> CVPixelBuffer {
    try imageOperation { () throws(OpenCVError) in
      let source = try imageLayout(layout)
      let type = pixelFormat ?? (source == .gray ? kCVPixelFormatType_OneComponent8 : kCVPixelFormatType_32BGRA)
      let format = try BufferFormat(type)
      // Metal texture caches need IOSurface-backed storage, including for sample buffers.
      let attributes = [kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]] as CFDictionary
      var output: CVPixelBuffer?
      let status = unsafe CVPixelBufferCreate(nil, cols, rows, type, attributes, &output)
      guard status == kCVReturnSuccess, let output else {
        throw imageError("Could not create \(CMFormatDescription.MediaSubType(rawValue: type)) buffer (\(status))")
      }
      switch format {
      case .biPlanar:
        CVBufferSetAttachment(
          output, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
      case .packed(.gray): break
      case .packed:
        CVBufferSetAttachment(
          output, kCVImageBufferAlphaChannelModeKey, kCVImageBufferAlphaChannelMode_StraightAlpha, .shouldPropagate)
      }
      try write(to: output, layout: source)
      return output
    }
  }

  /// Writes to a separate, exclusively held buffer of the same size, leaving row padding alone.
  /// Uses its alpha mode (straight if absent), or its 4:2:0 range and BT.601 or BT.709 matrix.
  public func write(to buffer: CVPixelBuffer, layout: PixelLayout? = nil) throws(OpenCVError) {
    try imageOperation { () throws(OpenCVError) in
      let source = try imageLayout(layout)
      guard cols == CVPixelBufferGetWidth(buffer), rows == CVPixelBufferGetHeight(buffer) else {
        throw imageError("The pixel buffer and matrix must have the same size")
      }
      let format = try BufferFormat(CVPixelBufferGetPixelFormatType(buffer))
      let flags: CVPixelBufferLockFlags = []
      let status = CVPixelBufferLockBaseAddress(buffer, flags)
      guard status == kCVReturnSuccess else { throw imageError("Could not lock pixel buffer (\(status))") }
      // Always unlock with the same flags, even on failure. A mismatched unlock can fail too.
      let result = Result { () throws(OpenCVError) in
        switch format {
        case .packed(let target):
          let dst = try unsafe lockedPixels(buffer, channels: target.channels)
          try unsafe checkDestination(dst, channels: target.channels)
          let multiply = target == .gray ? false : try premultiplied(buffer)
          try unsafe pixels(from: source, to: target).copyPixels(to: dst, premultiply: multiply)
          if target != .gray { CVBufferRemoveAttachment(buffer, kCVImageBufferAlphaChannelIsOpaque) }
        case .biPlanar:
          var planes = try unsafe CameraPlanes(locked: buffer)
          try unsafe planes.write(self, layout: source)
        }
      }
      let unlocked = CVPixelBufferUnlockBaseAddress(buffer, flags)
      try result.get()
      guard unlocked == kCVReturnSuccess else { throw imageError("Could not unlock pixel buffer (\(unlocked))") }
    }
  }

  // A read-only lock doesn't prevent a second write lock. Check the original source before
  // reordering channels or making any temporary copies, including for non-contiguous planes.
  @unsafe
  func checkDestination(_ dst: vImage_Buffer, channels: Int) throws(OpenCVError) {
    let start = unsafe UInt(bitPattern: dst.data)
    let count = unsafe (Int(dst.height) - 1) * dst.rowBytes + Int(dst.width) * channels
    let overlaps = unsafe withUnsafeBytes { bytes in
      let source = UInt(bitPattern: bytes.baseAddress)
      return source <= start ? start - source < bytes.count : source - start < count
    }
    if overlaps { throw imageError("Cannot write into a pixel buffer that the source matrix wraps") }
  }
}

private enum BufferFormat {
  case packed(PixelLayout)
  case biPlanar

  init(_ type: OSType) throws(OpenCVError) {
    switch type {
    case kCVPixelFormatType_OneComponent8: self = .packed(.gray)
    case kCVPixelFormatType_32BGRA: self = .packed(.bgra)
    case kCVPixelFormatType_32RGBA: self = .packed(.rgba)
    case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
      self = .biPlanar
    default: throw imageError("Unsupported Core Video pixel format \(CMFormatDescription.MediaSubType(rawValue: type))")
    }
  }
}

private func premultiplied(_ buffer: CVPixelBuffer) throws(OpenCVError) -> Bool {
  guard let mode = CVBufferCopyAttachment(buffer, kCVImageBufferAlphaChannelModeKey, nil) else { return false }
  if CFEqual(mode, kCVImageBufferAlphaChannelMode_PremultipliedAlpha) { return true }
  if CFEqual(mode, kCVImageBufferAlphaChannelMode_StraightAlpha) { return false }
  throw imageError("Unknown pixel buffer alpha mode")
}

// The only operation on another thread is the final unlock, after the last reader has gone.
private final class ReadLock: @unchecked Sendable {
  let buffer: CVPixelBuffer

  init(_ buffer: CVPixelBuffer) throws(OpenCVError) {
    let status = CVPixelBufferLockBaseAddress(buffer, .readOnly)
    guard status == kCVReturnSuccess else { throw imageError("Could not lock pixel buffer (\(status))") }
    self.buffer = buffer
  }

  deinit { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

  func wrap(plane: Int? = nil, channels: Int) throws(OpenCVError) -> Mat {
    let pixels = try unsafe lockedPixels(buffer, plane: plane, channels: channels)
    let width = unsafe Int(pixels.width)
    let height = unsafe Int(pixels.height)
    let stride = unsafe pixels.rowBytes
    let count = (height - 1) * stride + width * channels
    let bytes = unsafe UnsafeRawBufferPointer(start: pixels.data, count: count)
    return try unsafe Mat(
      wrapping: bytes, rows: height, cols: width, channels: channels, bytesPerRow: stride, owner: self)
  }
}

/// Valid only while the caller holds the lock. A plane's stride can differ from every other one.
@unsafe
func lockedPixels(_ buffer: CVPixelBuffer, plane: Int? = nil, channels: Int) throws(OpenCVError) -> vImage_Buffer {
  let width, height, stride: Int
  let data: UnsafeMutableRawPointer?
  if let plane {
    guard CVPixelBufferGetPlaneCount(buffer) == 2 else { throw imageError("Expected two planes") }
    width = CVPixelBufferGetWidthOfPlane(buffer, plane)
    height = CVPixelBufferGetHeightOfPlane(buffer, plane)
    stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, plane)
    unsafe data = CVPixelBufferGetBaseAddressOfPlane(buffer, plane)
  } else {
    guard !CVPixelBufferIsPlanar(buffer) else { throw imageError("Expected packed pixels") }
    width = CVPixelBufferGetWidth(buffer)
    height = CVPixelBufferGetHeight(buffer)
    stride = CVPixelBufferGetBytesPerRow(buffer)
    unsafe data = CVPixelBufferGetBaseAddress(buffer)
  }
  guard let data = unsafe data, width > 0, height > 0, width <= Int32.max, height <= Int32.max,
    stride >= width * channels, stride <= Int.max / height
  else { throw imageError("Invalid pixel buffer dimensions, stride or base address") }
  return unsafe vImage_Buffer(data: data, height: UInt(height), width: UInt(width), rowBytes: stride)
}
#endif
