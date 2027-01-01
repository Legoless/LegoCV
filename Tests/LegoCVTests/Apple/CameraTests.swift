#if canImport(CoreVideo)
import CoreVideo
import Foundation
import LegoCV
import Testing

private let full = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
private let video = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange

/// Fixed values from the BT.601 / BT.709 equations, independent of Accelerate. The two
/// coloured blocks contain Y'CbCr (100, 90, 170) and (130, 150, 80).
struct CameraCase: Sendable {
  let format: OSType
  let bt709: Bool
  let upper, lower: [UInt8]
  let lumaRGB, chromaRGB: [UInt8]

  func buffer() throws -> CVPixelBuffer {
    // Independent allocations and unequal strides catch using either plane's address or
    // padding to locate the other one.
    var addresses: [UnsafeMutableRawPointer?] = [
      .allocate(byteCount: 64, alignment: 16), .allocate(byteCount: 64, alignment: 16),
    ]
    var widths = [4, 2], heights = [4, 2], strides = [16, 32]
    var result: CVPixelBuffer?
    let status = CVPixelBufferCreateWithPlanarBytes(
      nil, 4, 4, format, nil, 0, 2, &addresses, &widths, &heights, &strides,
      { _, _, _, count, planes in
        for i in 0..<count { planes?[i]?.deallocate() }
      }, nil, nil, &result)
    if status != kCVReturnSuccess { for address in addresses { address?.deallocate() } }
    try #require(status == kCVReturnSuccess)
    let buffer = try #require(result)
    try #require(CVPixelBufferGetBytesPerRowOfPlane(buffer, 0) == 16)
    try #require(CVPixelBufferGetBytesPerRowOfPlane(buffer, 1) == 32)
    let matrix = bt709 ? kCVImageBufferYCbCrMatrix_ITU_R_709_2 : kCVImageBufferYCbCrMatrix_ITU_R_601_4
    CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, matrix, .shouldPropagate)
    try setTestPixels(buffer, plane: 0, bytes: [
      100, 100, 16, 235, 100, 100, 16, 235, 130, 130, 0, 255, 130, 130, 0, 255,
    ])
    try setTestPixels(buffer, plane: 1, bytes: [90, 170, 128, 128, 150, 80, 128, 128])
    return buffer
  }
}

private let cameraCases = [
  CameraCase(format: full, bt709: false, upper: [32, 83, 159], lower: [169, 157, 62],
    lumaRGB: [76, 150, 29], chromaRGB: [85, 255, 44, 22, 255, 107]),
  CameraCase(format: full, bt709: true, upper: [29, 87, 166], lower: [171, 148, 54],
    lumaRGB: [54, 182, 18], chromaRGB: [99, 255, 30, 13, 255, 116]),
  CameraCase(format: video, bt709: false, upper: [21, 79, 165], lower: [177, 163, 56],
    lumaRGB: [81, 145, 41], chromaRGB: [90, 240, 54, 34, 240, 110]),
  CameraCase(format: video, bt709: true, upper: [18, 84, 173], lower: [179, 154, 47],
    lumaRGB: [63, 173, 32], chromaRGB: [102, 240, 42, 26, 240, 118]),
]

@Suite(.checksKeptArguments) struct CameraTests {
  @Test(arguments: cameraCases)
  func decode(frame: CameraCase) throws {
    let buffer = try frame.buffer()
    let dark: [UInt8] = frame.format == full ? [16, 16, 16] : [0, 0, 0]
    let light: [UInt8] = frame.format == full ? [235, 235, 235] : [255, 255, 255]
    let top = [frame.upper, frame.upper, dark, light]
    let bottom = [frame.lower, frame.lower, [0, 0, 0], [255, 255, 255]]
    let pixels = top + top + bottom + bottom
    let bgra = try Mat(copying: buffer)
    #expect(bgra.shape == [4, 4])
    #expect(try bgra.elements(as: UInt8.self) == pixels.flatMap { $0 + [255] })
    let bgr = try Mat(copying: buffer, layout: .bgr)
    #expect(try bgr.elements(as: UInt8.self) == pixels.flatMap { $0 })
    let rgba = try Mat(copying: buffer, layout: .rgba)
    #expect(try rgba.elements(as: UInt8.self) == pixels.flatMap { [$0[2], $0[1], $0[0], 255] })
  }

  @Test(arguments: cameraCases)
  func encode(frame: CameraCase) throws {
    let buffer = try frame.buffer()
    let red: [UInt8] = [255, 0, 0], green: [UInt8] = [0, 255, 0], blue: [UInt8] = [0, 0, 255]
    let white: [UInt8] = [255, 255, 255]
    let row = [red, red, green, green]
    // The bottom-right block averages red, green, blue and white to neutral chroma.
    let pixels = row + row + [blue, blue, red, green, blue, blue, blue, white]
    let rgb = try Mat(rows: 4, cols: 4, channels: 3, elements: pixels.flatMap { $0 })
    try rgb.write(to: buffer, layout: .rgb)
    let r = frame.lumaRGB[0], g = frame.lumaRGB[1], b = frame.lumaRGB[2]
    let w: UInt8 = frame.format == full ? 255 : 235
    let y = try testPixels(buffer, plane: 0, active: 4, checkPadding: true)
    let cbcr = try testPixels(buffer, plane: 1, active: 4, checkPadding: true)
    #expect(y == [r, r, g, g, r, r, g, g, b, b, r, g, b, b, b, w])
    #expect(cbcr == frame.chromaRGB + [128, 128])
  }

  @Test func grayUsesConvertedColourInsteadOfRawLuma() throws {
    let camera = try #require(cameraCases.first { $0.bt709 && $0.format == video })
    let buffer = try camera.buffer()
    CVBufferSetAttachment(
      buffer, kCVImageBufferChromaLocationTopFieldKey, kCVImageBufferChromaLocation_Left, .shouldPropagate)
    let gray = try Mat(copying: buffer, layout: .gray)
    // The top-left BGR block (18, 84, 173) is gray 103. Its video-range Y samples are 100.
    #expect(try gray.elements(as: UInt8.self) == [
      103, 103, 0, 255, 103, 103, 0, 255, 125, 125, 0, 255, 125, 125, 0, 255,
    ])
    let planes = try Mat.planes(unsafelyWrapping: buffer)
    #expect(try planes.luma.element(at: [0, 0]) == UInt8(100))
    #expect(try planes.luma.element(at: [2, 0]) == UInt8(130))
  }

  @Test(arguments: [full, video])
  func newBuffersUse709(format: OSType) throws {
    let red: [UInt8] = [0, 0, 255, 128]
    let mat = try Mat(rows: 2, cols: 2, channels: 4, elements: red + red + red + red)
    let output = try mat.pixelBuffer(pixelFormat: format)
    #expect(CVPixelBufferGetPixelFormatType(output) == format)
    let matrix = try #require(CVBufferCopyAttachment(output, kCVImageBufferYCbCrMatrixKey, nil))
    #expect(CFEqual(matrix, kCVImageBufferYCbCrMatrix_ITU_R_709_2))
    #expect(try testPixels(output, plane: 0, active: 2) == Array(repeating: format == full ? 54 : 63, count: 4))
    #expect(try testPixels(output, plane: 1, active: 2) == (format == full ? [99, 255] : [102, 240]))
  }

  @Test func planesShareOneOwner() throws {
    weak var original: CVPixelBuffer?
    var planes = try autoreleasepool {
      let buffer = try cameraCases[0].buffer()
      original = buffer
      let planes = try Mat.planes(unsafelyWrapping: buffer)
      #expect(address(planes.luma) == UInt(bitPattern: CVPixelBufferGetBaseAddressOfPlane(buffer, 0)))
      #expect(address(planes.chroma) == UInt(bitPattern: CVPixelBufferGetBaseAddressOfPlane(buffer, 1)))
      #expect(planes.luma.bytesPerRow == CVPixelBufferGetBytesPerRowOfPlane(buffer, 0))
      #expect(planes.chroma.bytesPerRow == CVPixelBufferGetBytesPerRowOfPlane(buffer, 1))
      return planes
    }
    #expect(planes.luma.shape == [4, 4] && planes.luma.channels == 1)
    #expect(planes.chroma.shape == [2, 2] && planes.chroma.channels == 2)
    #expect(try planes.luma.elements(as: UInt8.self) == [
      100, 100, 16, 235, 100, 100, 16, 235, 130, 130, 0, 255, 130, 130, 0, 255,
    ])
    try planes.luma.setElement(7 as UInt8, at: [0, 0])
    #expect(original != nil)
    #expect(try planes.chroma.elements(as: UInt8.self) == [90, 170, 128, 128, 150, 80, 128, 128])
    try planes.chroma.setElement(9 as UInt8, at: [0, 0], channel: 1)
    #expect(original == nil)
  }

  @Test func missingOrUnsupportedMatrix() throws {
    let buffer = try testBuffer(video, width: 2, height: 2)
    try setTestPixels(buffer, plane: 0, bytes: [16, 16, 235, 235])
    try setTestPixels(buffer, plane: 1, bytes: [128, 128])
    let source = try Mat(rows: 2, cols: 2)
    #expect(throws: OpenCVError.self) { try Mat(unsafelyWrapping: buffer) }
    #expect(throws: OpenCVError.self) { try Mat(copying: buffer) }
    #expect(throws: OpenCVError.self) { try source.write(to: buffer) }
    CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, .shouldPropagate)
    #expect(throws: OpenCVError.self) { try Mat(copying: buffer) }
    #expect(throws: OpenCVError.self) { try source.write(to: buffer) }
    let planes = try Mat.planes(unsafelyWrapping: buffer)
    #expect(try planes.luma.elements(as: UInt8.self) == [16, 16, 235, 235])
    #expect(try planes.chroma.elements(as: UInt8.self) == [128, 128])
    #expect(throws: OpenCVError.self) { try Mat(rows: 3, cols: 3).pixelBuffer(pixelFormat: full) }
  }
}
#endif
