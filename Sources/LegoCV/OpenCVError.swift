internal import CLegoCV

/// An error from OpenCV, or from LegoCV's own checks, which use OpenCV's codes.
public struct OpenCVError: Error, Equatable, CustomStringConvertible {
  /// OpenCV's code from `cv::Error::Code`, for example -215 for a failed assertion and -4 when
  /// memory runs out. 1 stands for a C++ exception that is not OpenCV's.
  public let code: Int
  /// OpenCV's name for the code, for example "Assertion failed".
  public let name: String
  /// What went wrong, for example the condition that failed.
  public let message: String
  /// The function that reported the error. Empty if it is not known.
  public let function: String

  public var description: String {
    "\(name) (\(code))\(function.isEmpty ? "" : " in \(function)"): \(message)"
  }
}

/// Throws the error that the C function reported. Call it on the same thread, without an
/// `await` in between.
@inline(__always)
func check(_ status: lcv_status) throws(OpenCVError) {
  if status != 0 { throw OpenCVError(status: status) }
}

extension OpenCVError {
  @inline(never)
  init(status: lcv_status) {
    code = Int(status)
    name = unsafe String(cString: lcv_last_error_name())
    message = unsafe String(cString: lcv_last_error_message())
    function = unsafe String(cString: lcv_last_error_function())
  }
}

extension Int32 {
  /// For integer parameters. OpenCV uses 32 bits, and a plain conversion traps.
  init(checking value: Int) throws(OpenCVError) {
    guard let exact = Int32(exactly: value) else { throw OpenCVError(status: lcv_fail_int32(Int64(value))) }
    self = exact
  }
}
