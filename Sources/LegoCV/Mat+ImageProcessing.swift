internal import CLegoCV

/// A colour conversion for ``Mat/converted(_:)``.
public enum ColorConversion: Sendable {
  case bgrToGray, grayToBGR, bgrToRGB

  var cValue: lcv_color_conversion {
    switch self {
    case .bgrToGray: LCV_COLOR_BGR_TO_GRAY
    case .grayToBGR: LCV_COLOR_GRAY_TO_BGR
    case .bgrToRGB: LCV_COLOR_BGR_TO_RGB
    }
  }
}

/// How ``Mat/resized(width:height:interpolation:)`` computes new pixels.
public enum Interpolation: Sendable {
  case nearest, linear, cubic, area

  var cValue: lcv_interpolation {
    switch self {
    case .nearest: LCV_INTERPOLATION_NEAREST
    case .linear: LCV_INTERPOLATION_LINEAR
    case .cubic: LCV_INTERPOLATION_CUBIC
    case .area: LCV_INTERPOLATION_AREA
    }
  }
}

/// A point that a feature detector found, like `cv::KeyPoint`.
public struct KeyPoint: Sendable, Equatable {
  /// The position in pixels.
  public var x, y: Float
  /// The diameter of the area the feature describes.
  public var size: Float
  /// The direction in degrees, clockwise from the x axis, or -1.
  public var angle: Float
  /// The strength. Larger is better.
  public var response: Float
  /// The level of the image pyramid.
  public var octave: Int
  /// A number for grouping points, or -1.
  public var classID: Int

  init(_ point: lcv_keypoint) {
    x = point.x
    y = point.y
    size = point.size
    angle = point.angle
    response = point.response
    octave = Int(point.octave)
    classID = Int(point.class_id)
  }
}

/// The forms with `into:` give the same shape, type and values as a new result. They can reuse
/// the memory of a uniquely owned image of the same byte count. The destination may be the source.
/// If they throw, the destination may be empty. A shared Swift value can remain unchanged.
extension Mat {
  /// Changes the colour space, like `cv::cvtColor`.
  public func converted(_ conversion: ColorConversion) throws(OpenCVError) -> Mat {
    try withHandle { src throws(OpenCVError) in
      try Mat.output { dst throws(OpenCVError) in try check(unsafe lcv_cvt_color(src, dst, conversion.cValue)) }
    }
  }

  /// Changes the colour space, like `cv::cvtColor`.
  public func convert(_ conversion: ColorConversion, into destination: inout Mat) throws(OpenCVError) {
    try withHandle { src throws(OpenCVError) in
      try destination.withOutputHandle { dst throws(OpenCVError) in
        try check(unsafe lcv_cvt_color(src, dst, conversion.cValue))
      }
    }
  }

  /// Changes the size in pixels, like `cv::resize`.
  public func resized(
    width: Int, height: Int, interpolation: Interpolation = .linear
  ) throws(OpenCVError) -> Mat {
    var result = Mat()
    try resize(width: width, height: height, interpolation: interpolation, into: &result)
    return result
  }

  /// Changes the size in pixels, like `cv::resize`.
  public func resize(
    width: Int, height: Int, interpolation: Interpolation = .linear, into destination: inout Mat
  ) throws(OpenCVError) {
    let (width, height) = (try Int32(checking: width), try Int32(checking: height))
    try withHandle { src throws(OpenCVError) in
      try destination.withOutputHandle { dst throws(OpenCVError) in
        try check(unsafe lcv_resize(src, dst, width, height, interpolation.cValue))
      }
    }
  }

  /// Blurs with a Gaussian filter, like `cv::GaussianBlur`.
  ///
  /// - Parameters:
  ///   - kernel: The size of the filter in pixels. Both sides are odd, or 0 to derive them from sigma.
  ///   - sigmaY: The deviation in y direction, or 0 to use `sigmaX`.
  public func gaussianBlurred(
    kernel: (width: Int, height: Int), sigmaX: Double, sigmaY: Double = 0
  ) throws(OpenCVError) -> Mat {
    var result = Mat()
    try gaussianBlur(kernel: kernel, sigmaX: sigmaX, sigmaY: sigmaY, into: &result)
    return result
  }

  /// Blurs with a Gaussian filter, like `cv::GaussianBlur`. See ``gaussianBlurred(kernel:sigmaX:sigmaY:)``.
  public func gaussianBlur(
    kernel: (width: Int, height: Int), sigmaX: Double, sigmaY: Double = 0, into destination: inout Mat
  ) throws(OpenCVError) {
    let (width, height) = (try Int32(checking: kernel.width), try Int32(checking: kernel.height))
    try withHandle { src throws(OpenCVError) in
      try destination.withOutputHandle { dst throws(OpenCVError) in
        try check(unsafe lcv_gaussian_blur(src, dst, width, height, sigmaX, sigmaY))
      }
    }
  }

  /// Finds edges, like `cv::Canny`. The result is 255 on edges and 0 elsewhere.
  ///
  /// - Parameters:
  ///   - low: Edges connected to a strong one count from this gradient on.
  ///   - high: Edges always count from this gradient on.
  ///   - aperture: The size of the Sobel filter: 3, 5 or 7.
  ///   - l2Gradient: Whether to use the exact gradient magnitude instead of a faster estimate.
  public func canny(
    low: Double, high: Double, aperture: Int = 3, l2Gradient: Bool = false
  ) throws(OpenCVError) -> Mat {
    var result = Mat()
    try canny(low: low, high: high, aperture: aperture, l2Gradient: l2Gradient, into: &result)
    return result
  }

  /// Finds edges, like `cv::Canny`. See ``canny(low:high:aperture:l2Gradient:)``.
  public func canny(
    low: Double, high: Double, aperture: Int = 3, l2Gradient: Bool = false, into destination: inout Mat
  ) throws(OpenCVError) {
    let aperture = try Int32(checking: aperture)
    try withHandle { src throws(OpenCVError) in
      try destination.withOutputHandle { dst throws(OpenCVError) in
        try check(unsafe lcv_canny(src, dst, low, high, aperture, l2Gradient))
      }
    }
  }

  /// Finds and describes features, like `cv::ORB` with its default settings.
  ///
  /// Row `i` of `descriptors` has the 32 bytes that describe `keyPoints[i]`. Features closer than
  /// 31 pixels to the border are not found.
  public func orb(maxFeatures: Int = 500) throws(OpenCVError) -> (keyPoints: [KeyPoint], descriptors: Mat) {
    let maxFeatures = try Int32(checking: maxFeatures)
    var points: UnsafeMutablePointer<lcv_keypoint>?
    defer { unsafe lcv_free(points) }
    var count = 0
    let descriptors = try withHandle { image throws(OpenCVError) in
      try Mat.output { dst throws(OpenCVError) in try check(unsafe lcv_orb(image, maxFeatures, &points, &count, dst)) }
    }
    return (unsafe UnsafeBufferPointer(start: points, count: count).map(KeyPoint.init), descriptors)
  }
}
