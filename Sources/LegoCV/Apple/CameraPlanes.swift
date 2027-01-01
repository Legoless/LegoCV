#if canImport(CoreVideo) && canImport(Accelerate)
internal import Accelerate
import CoreVideo

/// vImage accepts the actual matrix and range, unlike cv::cvtColor's fixed NV12 conversion.
/// The caller keeps both planes locked for the whole conversion.
@unsafe
struct CameraPlanes {
  private var y, cbcr: vImage_Buffer
  private var range: vImage_YpCbCrPixelRange
  private var matrix: vImage_ARGBToYpCbCrMatrix

  init(locked buffer: CVPixelBuffer) throws(OpenCVError) {
    let tag = CVBufferCopyAttachment(buffer, kCVImageBufferYCbCrMatrixKey, nil)
    if let tag, CFEqual(tag, kCVImageBufferYCbCrMatrix_ITU_R_709_2) {
      unsafe matrix = .itu_R_709_2
    } else if let tag, CFEqual(tag, kCVImageBufferYCbCrMatrix_ITU_R_601_4) {
      unsafe matrix = .itu_R_601_4
    } else {
      throw imageError("Missing or unsupported YCbCr matrix. Expected BT.601 or BT.709")
    }

    let full = CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
    unsafe range = vImage_YpCbCrPixelRange(
      Yp_bias: full ? 0 : 16, CbCr_bias: 128, YpRangeMax: full ? 255 : 235, CbCrRangeMax: full ? 255 : 240,
      YpMax: full ? 255 : 235, YpMin: full ? 0 : 16, CbCrMax: full ? 255 : 240, CbCrMin: full ? 1 : 16)
    unsafe y = try lockedPixels(buffer, plane: 0, channels: 1)
    unsafe cbcr = try lockedPixels(buffer, plane: 1, channels: 2)
    guard unsafe y.width == CVPixelBufferGetWidth(buffer), unsafe y.height == CVPixelBufferGetHeight(buffer),
      unsafe y.width == 2 * cbcr.width, unsafe y.height == 2 * cbcr.height
    else { throw imageError("Expected an even-sized 4:2:0 image and half-sized chroma plane") }
  }

  mutating func bgra() throws(OpenCVError) -> Mat {
    var info = vImage_YpCbCrToARGB()
    // Invert the Swift value above. vImage's inverse constants are imported as mutable C globals.
    // Cr = (R - Y') / (2 * (1 - Kr)), likewise for Cb. Solve Y' = Kr R + Kg G + Kb B for G.
    let (kr, kg, kb) = unsafe (matrix.R_Yp, matrix.G_Yp, matrix.B_Yp)
    let red = 2 * (1 - kr)
    let blue = 2 * (1 - kb)
    var inverse = vImage_YpCbCrToARGBMatrix(Yp: 1, Cr_R: red, Cr_G: -kr * red / kg, Cb_G: -kb * blue / kg, Cb_B: blue)
    try unsafe checkImage(vImageConvert_YpCbCrToARGB_GenerateConversion(
      &inverse, &range, &info, kvImage420Yp8_CbCr8, kvImageARGB8888, 0))
    return try unsafe Mat(width: Int(y.width), height: Int(y.height), layout: .bgra) { dst throws(OpenCVError) in
      try unsafe checkImage(vImageConvert_420Yp8_CbCr8ToARGB8888(&y, &cbcr, &dst, &info, [3, 2, 1, 0], 255, 0))
    }
  }

  mutating func write(_ image: Mat, layout: PixelLayout) throws(OpenCVError) {
    try unsafe image.checkDestination(y, channels: 1)
    try unsafe image.checkDestination(cbcr, channels: 2)
    var info = vImage_ARGBToYpCbCr()
    try unsafe checkImage(vImageConvert_ARGBToYpCbCr_GenerateConversion(
      &matrix, &range, &info, kvImageARGB8888, kvImage420Yp8_CbCr8, 0))
    try unsafe image.pixels(from: layout, to: .bgra).withImageBuffer { src throws(OpenCVError) in
      try unsafe checkImage(vImageConvert_ARGB8888To420Yp8_CbCr8(&src, &y, &cbcr, &info, [3, 2, 1, 0], 0))
    }
  }
}
#endif
