#if canImport(CoreMedia) && canImport(CoreVideo) && canImport(Accelerate)
import CoreMedia
import CoreVideo

extension Mat {
  /// Copies a ready video sample using the same layout and colour rules as its pixel buffer.
  public init(copying sample: CMSampleBuffer, layout: PixelLayout? = nil) throws(OpenCVError) {
    self = try imageOperation { () throws(OpenCVError) in
      try Mat(copying: sample.readyImage(), layout: layout)
    }
  }

  /// Borrows a ready sample's packed pixels in their native order. The matrix retains the pixel
  /// buffer independently of the sample. Don't modify that buffer while the pixels are shared.
  @unsafe
  public init(unsafelyWrapping sample: CMSampleBuffer) throws(OpenCVError) {
    self = try imageOperation { () throws(OpenCVError) in
      try unsafe Mat(unsafelyWrapping: sample.readyImage())
    }
  }

  /// Copies the pixels into a ready, IOSurface-backed video sample with the supplied timing.
  public func sampleBuffer(
    timing: CMSampleTimingInfo, layout: PixelLayout? = nil, pixelFormat: OSType? = nil
  ) throws(OpenCVError) -> CMSampleBuffer {
    try imageOperation { () throws(OpenCVError) in
      let buffer = try pixelBuffer(layout: layout, pixelFormat: pixelFormat)
      do {
        let format = try CMVideoFormatDescription(imageBuffer: buffer)
        return try CMSampleBuffer(imageBuffer: buffer, formatDescription: format, sampleTiming: timing)
      } catch {
        throw imageError("Could not create video sample: \(error)")
      }
    }
  }
}

extension CMSampleBuffer {
  fileprivate func readyImage() throws(OpenCVError) -> CVPixelBuffer {
    guard isValid, dataReadiness == .ready, let imageBuffer else {
      throw imageError("Expected a valid, ready sample with a pixel buffer")
    }
    return imageBuffer
  }
}
#endif
