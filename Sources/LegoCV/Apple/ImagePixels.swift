#if canImport(Accelerate)
internal import Accelerate
internal import CLegoCV

/// The byte order of an 8-bit image in a ``Mat``. Copied images use straight (unpremultiplied) alpha.
/// A matrix doesn't store its layout. When exporting, the defaults are gray, BGR and BGRA for
/// one, three and four channels respectively. Pass the same layout back for RGB or RGBA.
@nonexhaustive public enum PixelLayout: Sendable {
  case gray, bgr, bgra, rgb, rgba

  var channels: Int {
    switch self {
    case .gray: 1
    case .bgr, .rgb: 3
    case .bgra, .rgba: 4
    }
  }

  var blueFirst: Bool { self == .bgr || self == .bgra }
}

/// Report the public conversion the caller used, including when a helper or nested conversion fails.
func imageOperation<R>(
  _ function: String = #function, _ body: () throws(OpenCVError) -> R
) throws(OpenCVError) -> R {
  do {
    return try body()
  } catch {
    throw OpenCVError(code: error.code, name: error.name, message: error.message, function: "Mat.\(function)")
  }
}

func imageError(_ message: String) -> OpenCVError {
  OpenCVError(code: -5, name: "Bad argument", message: message, function: "")
}

func checkImage(_ status: vImage_Error) throws(OpenCVError) {
  guard status == kvImageNoError else {
    throw OpenCVError(code: -2, name: "vImage error", message: "Status \(status)", function: "")
  }
}

extension Mat {
  func imageLayout(_ layout: PixelLayout?) throws(OpenCVError) -> PixelLayout {
    guard depth == .uint8, shape.count == 2, !isEmpty else {
      throw imageError("Expected a nonempty two-dimensional UInt8 image")
    }
    let order = layout ?? (channels == 1 ? .gray : channels == 3 ? .bgr : .bgra)
    guard order.channels == channels else {
      throw imageError("Layout \(order) doesn't match \(channels) channels")
    }
    return order
  }

  /// vImage uses mutable pointers even for inputs. Only read the pixels inside this closure.
  @unsafe
  func withImageBuffer(_ body: (inout vImage_Buffer) throws(OpenCVError) -> Void) throws(OpenCVError) {
    try unsafe withUnsafeBytes { bytes throws(OpenCVError) in
      var buffer = unsafe vImage_Buffer(
        data: UnsafeMutableRawPointer(mutating: bytes.baseAddress), height: UInt(rows), width: UInt(cols),
        rowBytes: bytesPerRow)
      try unsafe body(&buffer)
    }
  }

  /// Fills a new matrix without letting vImage or Core Graphics keep a pointer to its pixels.
  @unsafe
  init(
    width: Int, height: Int, layout: PixelLayout, fill: (inout vImage_Buffer) throws(OpenCVError) -> Void
  ) throws(OpenCVError) {
    try self.init(rows: height, cols: width, channels: layout.channels)
    try withMutableHandle { handle throws(OpenCVError) in
      var buffer = unsafe vImage_Buffer(
        data: lcv_mat_data(handle), height: UInt(height), width: UInt(width), rowBytes: lcv_mat_bytes_per_row(handle))
      try unsafe fill(&buffer)
    }
  }

  /// Convert between straight-alpha layouts. Like cv::cvtColor, dropping alpha ignores it.
  func pixels(from source: PixelLayout, to target: PixelLayout) throws(OpenCVError) -> Mat {
    if source == target { return self }
    if target == .gray {
      // cv::cvtColor reads BGR with or without alpha.
      return try (source.blueFirst ? self : pixels(from: source, to: .bgr)).converted(.bgrToGray)
    }
    if source == .gray && target.channels == 3 { return try converted(.grayToBGR) }
    if source.channels == 3 && target.channels == 3 { return try converted(.bgrToRGB) }

    return try unsafe Mat(width: cols, height: rows, layout: target) { dst throws(OpenCVError) in
      try unsafe withImageBuffer { src throws(OpenCVError) in
        let swap = source.blueFirst != target.blueFirst
        let status: vImage_Error
        if source == .gray {
          var green = unsafe src
          var blue = unsafe src
          status = unsafe vImageConvert_Planar8ToBGRX8888(&blue, &green, &src, 255, &dst, 0)
        } else if source.channels == 3 {
          status = unsafe swap
            ? vImageConvert_RGB888toBGRA8888(&src, nil, 255, &dst, false, 0)
            : vImageConvert_RGB888toRGBA8888(&src, nil, 255, &dst, false, 0)
        } else if target.channels == 3 {
          status = unsafe swap
            ? vImageConvert_BGRA8888toRGB888(&src, &dst, 0)
            : vImageConvert_RGBA8888toRGB888(&src, &dst, 0)
        } else {
          status = unsafe vImagePermuteChannels_ARGB8888(&src, &dst, [2, 1, 0, 3], 0)
        }
        try checkImage(status)
      }
    }
  }

  /// Copies just the active bytes of each row. RGBA and BGRA both have alpha last in memory.
  @unsafe
  func copyPixels(to destination: vImage_Buffer, premultiply: Bool) throws(OpenCVError) {
    try unsafe withImageBuffer { src throws(OpenCVError) in
      var dst = unsafe destination
      let status = unsafe premultiply
        ? vImagePremultiplyData_RGBA8888(&src, &dst, 0)
        : vImageCopyBuffer(&src, &dst, channels, 0)
      try checkImage(status)
    }
  }
}
#endif
