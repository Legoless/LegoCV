#if canImport(UIKit) || canImport(AppKit)
import CoreGraphics

extension Mat {
  fileprivate func pointSize(scale: CGFloat) throws(OpenCVError) -> CGSize {
    let size = CGSize(width: CGFloat(cols) / scale, height: CGFloat(rows) / scale)
    guard scale.isFinite, scale > 0, size.width.isFinite, size.height.isFinite else {
      throw imageError("Expected a positive, finite image scale")
    }
    return size
  }
}
#endif

#if canImport(UIKit)
internal import CoreImage
import ImageIO
import UIKit

extension Mat {
  /// Copies the full-resolution pixels upright, independent of the image's point size.
  public init(copying image: UIImage, layout: PixelLayout = .bgra) throws(OpenCVError) {
    self = try imageOperation { () throws(OpenCVError) in
      let pixels: CGImage
      if let cg = image.cgImage {
        pixels = cg
      } else if let ci = image.ciImage, !ci.extent.isInfinite, !ci.extent.isEmpty,
        let cg = CIContext().createCGImage(ci, from: ci.extent)
      {
        pixels = cg
      } else {
        throw imageError("Expected a UIImage with a CGImage or a finite CIImage")
      }
      // UIImage.Orientation and CGImagePropertyOrientation have different raw values.
      let orientation: CGImagePropertyOrientation
      switch image.imageOrientation {
      case .up: orientation = .up
      case .upMirrored: orientation = .upMirrored
      case .down: orientation = .down
      case .downMirrored: orientation = .downMirrored
      case .left: orientation = .left
      case .leftMirrored: orientation = .leftMirrored
      case .right: orientation = .right
      case .rightMirrored: orientation = .rightMirrored
      @unknown default: throw imageError("Unknown UIImage orientation")
      }
      return try Mat(copying: pixels, layout: layout, orientation: orientation)
    }
  }

  /// Copies the pixels without resampling. Pass the original image's scale to keep its point size.
  public func uiImage(layout: PixelLayout? = nil, scale: CGFloat = 1) throws(OpenCVError) -> UIImage {
    try imageOperation { () throws(OpenCVError) in
      _ = try pointSize(scale: scale)
      return try UIImage(cgImage: cgImage(layout: layout), scale: scale, orientation: .up)
    }
  }
}
#endif

#if canImport(AppKit)
import AppKit

extension Mat {
  /// Copies the representation AppKit selects, which may be the smallest version of an icon.
  /// As with CGImage, 8-bit premultiplication loses colour precision at low alpha.
  @MainActor public init(copying image: NSImage, layout: PixelLayout = .bgra) throws(OpenCVError) {
    self = try imageOperation { () throws(OpenCVError) in
      guard let pixels = unsafe image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        throw imageError("NSImage has no bitmap representation")
      }
      return try Mat(copying: pixels, layout: layout)
    }
  }

  /// Copies the pixels with a point size equal to the pixel size divided by the scale.
  @MainActor public func nsImage(layout: PixelLayout? = nil, scale: CGFloat = 1) throws(OpenCVError) -> NSImage {
    try imageOperation { () throws(OpenCVError) in
      let size = try pointSize(scale: scale)
      return try NSImage(cgImage: cgImage(layout: layout), size: size)
    }
  }
}
#endif
