#if canImport(CoreGraphics) && canImport(ImageIO) && canImport(Accelerate)
internal import Accelerate
import CoreGraphics
import ImageIO

extension Mat {
  /// Converts to upright 8-bit sRGB with straight alpha, defaulting to BGRA even for gray input.
  /// Core Graphics premultiplies at 8 bits, so low alpha loses colour precision and zero gives black.
  public init(
    copying image: CGImage, layout: PixelLayout = .bgra, orientation: CGImagePropertyOrientation = .up
  ) throws(OpenCVError) {
    self = try imageOperation { () throws(OpenCVError) in
      guard let model = image.colorSpace?.model, [.rgb, .monochrome, .indexed].contains(model),
        !image.isMask, image.bitsPerComponent <= 16
      else { throw imageError("Expected a gray, indexed or RGB CGImage with at most 16 bits per component") }

      // Draw with alpha even for gray: a CGImage doesn't say that it has a mask.
      let order: PixelLayout = layout.blueFirst ? .bgra : .rgba
      let bounds = CGRect(x: 0, y: 0, width: image.width, height: image.height)
      let transform = try orientation.uprightTransform(width: bounds.width, height: bounds.height)
      let rotated = transform.a == 0
      let width = rotated ? image.height : image.width
      let height = rotated ? image.width : image.height
      let result = try unsafe Mat(width: width, height: height, layout: order) { dst throws(OpenCVError) in
        let context = try unsafe order.context(width: width, height: height, data: dst.data, stride: dst.rowBytes)
        context.interpolationQuality = .none
        context.setBlendMode(.copy)
        context.concatenate(transform)
        context.draw(image, in: bounds)
        var src = unsafe dst
        try unsafe checkImage(vImageUnpremultiplyData_RGBA8888(&src, &dst, 0))
      }
      guard layout == .gray, model == .monochrome else { return try result.pixels(from: order, to: layout) }
      // Core Graphics drew gray as equal red, green and blue, so one channel is enough.
      return try unsafe Mat(width: width, height: height, layout: .gray) { dst throws(OpenCVError) in
        try unsafe result.withImageBuffer { src throws(OpenCVError) in
          try unsafe checkImage(vImageExtractChannel_ARGB8888(&src, &dst, 1, 0))
        }
      }
    }
  }

  /// Copies 8-bit pixels to a gray or premultiplied colour image. Colour values are labelled
  /// sRGB without a gamut conversion, even if the matrix came from a Display P3 camera frame.
  public func cgImage(layout: PixelLayout? = nil) throws(OpenCVError) -> CGImage {
    try imageOperation { () throws(OpenCVError) in
      let source = try imageLayout(layout)
      let order: PixelLayout = source == .gray ? .gray : source.blueFirst ? .bgra : .rgba
      let context = try unsafe order.context(width: cols, height: rows, data: nil, stride: 0)
      guard let data = unsafe context.data else { throw imageError("Missing bitmap pixels") }
      let dst = unsafe vImage_Buffer(data: data, height: UInt(rows), width: UInt(cols), rowBytes: context.bytesPerRow)
      try unsafe pixels(from: source, to: order).copyPixels(to: dst, premultiply: order != .gray)
      guard let image = context.makeImage() else { throw imageError("Could not create CGImage") }
      return image
    }
  }
}

extension PixelLayout {
  @unsafe
  fileprivate func context(
    width: Int, height: Int, data: UnsafeMutableRawPointer?, stride: Int
  ) throws(OpenCVError) -> CGContext {
    let space: CGColorSpace?
    let info: UInt32
    if self == .gray {
      space = CGColorSpaceCreateDeviceGray()
      info = CGImageAlphaInfo.none.rawValue
    } else {
      space = CGColorSpace(name: CGColorSpace.sRGB)
      info = blueFirst
        ? CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        : CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
    }
    guard let space, let context = unsafe CGContext(
      data: data, width: width, height: height, bitsPerComponent: 8, bytesPerRow: stride,
      space: space, bitmapInfo: info)
    else { throw imageError("Could not create bitmap context") }
    return context
  }
}

extension CGImagePropertyOrientation {
  /// Maps the source rectangle into the upright rectangle in Quartz's bottom-left coordinates.
  fileprivate func uprightTransform(width w: CGFloat, height h: CGFloat) throws(OpenCVError) -> CGAffineTransform {
    switch self {
    case .up: .identity
    case .upMirrored: CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: w, ty: 0)
    case .down: CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: w, ty: h)
    case .downMirrored: CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: h)
    case .leftMirrored: CGAffineTransform(a: 0, b: -1, c: -1, d: 0, tx: h, ty: w)
    case .right: CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: w)
    case .rightMirrored: CGAffineTransform(a: 0, b: 1, c: 1, d: 0, tx: 0, ty: 0)
    case .left: CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: h, ty: 0)
    @unknown default: throw imageError("Unknown image orientation")
    }
  }
}
#endif
