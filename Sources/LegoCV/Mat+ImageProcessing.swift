/// Shortcuts for common functions in ``CV``, which has all of them with every argument.
///
/// The forms with `into:` give the same shape, type and values as a new result. They can reuse
/// the memory of a uniquely owned image of the same byte count. The destination may be the source.
/// If they throw, the destination may be empty. A shared Swift value can remain unchanged.
extension Mat {
  /// Changes the colour space, like `cv::cvtColor`.
  public func converted(_ code: ColorConversionCodes) throws(OpenCVError) -> Mat {
    try CV.cvtColor(self, code: code)
  }

  /// Changes the colour space, like `cv::cvtColor`.
  public func convert(_ code: ColorConversionCodes, into destination: inout Mat) throws(OpenCVError) {
    try CV.cvtColor(self, code: code, into: &destination)
  }

  /// Changes the size in pixels, like `cv::resize`.
  public func resized(to size: Size, interpolation: InterpolationFlags = .linear) throws(OpenCVError) -> Mat {
    try CV.resize(self, dsize: size, interpolation: interpolation)
  }

  /// Changes the size in pixels, like `cv::resize`.
  public func resize(
    to size: Size, interpolation: InterpolationFlags = .linear, into destination: inout Mat
  ) throws(OpenCVError) {
    try CV.resize(self, dsize: size, interpolation: interpolation, into: &destination)
  }

  /// Blurs with a Gaussian filter, like `cv::GaussianBlur`.
  ///
  /// - Parameters:
  ///   - kernel: The size of the filter in pixels. Both sides are odd, or 0 to derive them from sigma.
  ///   - sigmaY: The deviation in y direction, or 0 to use `sigmaX`.
  public func gaussianBlurred(kernel: Size, sigmaX: Double, sigmaY: Double = 0) throws(OpenCVError) -> Mat {
    try CV.GaussianBlur(self, ksize: kernel, sigmaX: sigmaX, sigmaY: sigmaY)
  }

  /// Blurs with a Gaussian filter, like `cv::GaussianBlur`. See ``gaussianBlurred(kernel:sigmaX:sigmaY:)``.
  public func gaussianBlur(
    kernel: Size, sigmaX: Double, sigmaY: Double = 0, into destination: inout Mat
  ) throws(OpenCVError) {
    try CV.GaussianBlur(self, ksize: kernel, sigmaX: sigmaX, sigmaY: sigmaY, into: &destination)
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
    try CV.Canny(self, threshold1: low, threshold2: high, apertureSize: aperture, l2gradient: l2Gradient)
  }

  /// Finds edges, like `cv::Canny`. See ``canny(low:high:aperture:l2Gradient:)``.
  public func canny(
    low: Double, high: Double, aperture: Int = 3, l2Gradient: Bool = false, into destination: inout Mat
  ) throws(OpenCVError) {
    try CV.Canny(
      self, threshold1: low, threshold2: high, apertureSize: aperture, l2gradient: l2Gradient, into: &destination)
  }
}
