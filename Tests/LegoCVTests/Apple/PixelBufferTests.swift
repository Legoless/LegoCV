#if canImport(CoreVideo)
import CoreGraphics
import CoreVideo
import Foundation
import IOSurface
import LegoCV
import Testing

/// Request padding even for tiny rows. The fixtures below use widths well under 64 bytes.
func testBuffer(_ type: OSType, width: Int, height: Int) throws -> CVPixelBuffer {
  let attributes = [kCVPixelBufferBytesPerRowAlignmentKey: 64] as CFDictionary
  var output: CVPixelBuffer?
  let status = CVPixelBufferCreate(nil, width, height, type, attributes, &output)
  try #require(status == kCVReturnSuccess)
  return try #require(output)
}

private func withTestRows<R>(
  _ buffer: CVPixelBuffer, plane: Int?, flags: CVPixelBufferLockFlags,
  _ body: (UnsafeMutableRawBufferPointer, Int, Int) throws -> R
) throws -> R {
  try #require(CVPixelBufferLockBaseAddress(buffer, flags) == kCVReturnSuccess)
  defer { #expect(CVPixelBufferUnlockBaseAddress(buffer, flags) == kCVReturnSuccess) }
  let data: UnsafeMutableRawPointer?
  let stride, height: Int
  if let plane {
    data = CVPixelBufferGetBaseAddressOfPlane(buffer, plane)
    stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, plane)
    height = CVPixelBufferGetHeightOfPlane(buffer, plane)
  } else {
    data = CVPixelBufferGetBaseAddress(buffer)
    stride = CVPixelBufferGetBytesPerRow(buffer)
    height = CVPixelBufferGetHeight(buffer)
  }
  let start = try #require(data)
  return try body(UnsafeMutableRawBufferPointer(start: start, count: stride * height), stride, height)
}

/// Fill padding with a sentinel so counting it as pixels or overwriting it is visible.
func setTestPixels(_ buffer: CVPixelBuffer, plane: Int? = nil, bytes: [UInt8]) throws {
  try withTestRows(buffer, plane: plane, flags: []) { memory, stride, height in
    let active = bytes.count / height
    try #require(active * height == bytes.count && active < stride)
    memory.initializeMemory(as: UInt8.self, repeating: 222)
    for row in 0..<height {
      let start = row * active
      memory[(row * stride)..<(row * stride + active)].copyBytes(from: bytes[start..<(start + active)])
    }
  }
}

func testPixels(
  _ buffer: CVPixelBuffer, plane: Int? = nil, active: Int, checkPadding: Bool = false
) throws -> [UInt8] {
  try withTestRows(buffer, plane: plane, flags: .readOnly) { memory, stride, height in
    try #require(stride >= active)
    var bytes: [UInt8] = []
    for row in 0..<height {
      let start = row * stride
      bytes += memory[start..<(start + active)]
      if checkPadding { #expect(memory[(start + active)..<(start + stride)].allSatisfy { $0 == 222 }) }
    }
    return bytes
  }
}

@Suite(.checksKeptArguments) struct PixelBufferTests {
  @Test func displayP3FrameKeepsItsNumbers() throws {
    let buffer = try testBuffer(kCVPixelFormatType_32BGRA, width: 1, height: 1)
    CVBufferSetAttachment(
      buffer, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_P3_D65, .shouldPropagate)
    // Same P3 colour as CGImageTests.displayP3BecomesSRGB, in BGRA order.
    let bytes: [UInt8] = [120, 90, 180, 255]
    try setTestPixels(buffer, bytes: bytes)
    let mat = try Mat(copying: buffer)
    #expect(try mat.elements(as: UInt8.self) == bytes)
    let image = try mat.cgImage()
    #expect(image.colorSpace?.name == CGColorSpace.sRGB)
    #expect(try testImageBytes(image) == bytes)
  }

  @Test func newBuffersAdvertiseStraightAlpha() throws {
    let image = try Mat(rows: 1, cols: 1, channels: 4, elements: [200, 100, 50, 128] as [UInt8])
    let buffer = try image.pixelBuffer()
    var propagation = CVAttachmentMode.shouldNotPropagate
    let mode = try #require(CVBufferCopyAttachment(buffer, kCVImageBufferAlphaChannelModeKey, &propagation))
    #expect(CFEqual(mode, kCVImageBufferAlphaChannelMode_StraightAlpha))
    #expect(propagation == .shouldPropagate)
    #expect(try testPixels(buffer, active: 4) == [200, 100, 50, 128])
  }

  @Test func writingTranslucentPixelsClearsOpaqueHint() throws {
    let buffer = try testBuffer(kCVPixelFormatType_32BGRA, width: 1, height: 1)
    CVBufferSetAttachment(buffer, kCVImageBufferAlphaChannelIsOpaque, kCFBooleanTrue, .shouldPropagate)
    let image = try Mat(rows: 1, cols: 1, channels: 4, elements: [100, 50, 25, 128] as [UInt8])
    try image.write(to: buffer)
    #expect(CVBufferCopyAttachment(buffer, kCVImageBufferAlphaChannelIsOpaque, nil) == nil)
    #expect(try testPixels(buffer, active: 4) == [100, 50, 25, 128])
  }

  @Test func writesBalanceLocksOnSuccessAndFailure() throws {
    let image = try Mat(rows: 2, cols: 2, elements: [10, 20, 30, 40] as [UInt8])
    let buffer = try Mat(rows: 2, cols: 2).pixelBuffer(pixelFormat: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
    let surface = try #require(CVPixelBufferGetIOSurface(buffer)).takeUnretainedValue()
    // Fail after taking the write lock. The next write must acquire and release a fresh one.
    CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, .shouldPropagate)
    let failed = #expect(throws: OpenCVError.self) { try image.write(to: buffer) }
    #expect(failed?.function == "Mat.write(to:layout:)")
    CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
    let seed = IOSurfaceGetSeed(surface)
    try image.write(to: buffer)
    #expect(IOSurfaceGetSeed(surface) != seed)
    #expect(try testPixels(buffer, plane: 0, active: 2) == [10, 20, 30, 40])
  }

  @Test func unsupportedFormatsNameTheOperationAndFourCC() throws {
    let type = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
    let input = try testBuffer(type, width: 4, height: 4)
    let mat = try Mat(rows: 4, cols: 4)
    let copying = #expect(throws: OpenCVError.self) { try Mat(copying: input) }
    #expect(copying?.function == "Mat.init(copying:layout:)")
    #expect(copying?.message.contains("x420") == true)
    let wrapping = #expect(throws: OpenCVError.self) { try Mat(unsafelyWrapping: input) }
    #expect(wrapping?.function == "Mat.init(unsafelyWrapping:)")
    #expect(wrapping?.message.contains("x420") == true)
    let planes = #expect(throws: OpenCVError.self) { try Mat.planes(unsafelyWrapping: input) }
    #expect(planes?.function == "Mat.planes(unsafelyWrapping:)")
    #expect(planes?.message.contains("x420") == true)
    let writing = #expect(throws: OpenCVError.self) { try mat.write(to: input) }
    #expect(writing?.function == "Mat.write(to:layout:)")
    #expect(writing?.message.contains("x420") == true)
    let creating = #expect(throws: OpenCVError.self) { try mat.pixelBuffer(pixelFormat: type) }
    #expect(creating?.function == "Mat.pixelBuffer(layout:pixelFormat:)")
    #expect(creating?.message.contains("x420") == true)
  }

  @Test func paddedBGRAAndSharedWrites() throws {
    let buffer = try testBuffer(kCVPixelFormatType_32BGRA, width: 1, height: 2)
    let native: [UInt8] = [10, 20, 30, 128, 40, 50, 60, 255]
    try setTestPixels(buffer, bytes: native)
    let copy = try Mat(copying: buffer)
    var view = try Mat(unsafelyWrapping: buffer)
    #expect(copy.bytesPerRow == 4)
    #expect(view.bytesPerRow == CVPixelBufferGetBytesPerRow(buffer))
    #expect(address(copy) != address(view))
    #expect(address(view) == UInt(bitPattern: CVPixelBufferGetBaseAddress(buffer)))
    #expect(try copy.elements(as: UInt8.self) == native)
    #expect(try view.elements(as: UInt8.self) == native)
    #expect(try Mat(copying: buffer, layout: .rgba).elements(as: UInt8.self) == [30, 20, 10, 128, 60, 50, 40, 255])
    #expect(try Mat(copying: buffer, layout: .rgb).elements(as: UInt8.self) == [30, 20, 10, 60, 50, 40])
    #expect(try Mat(copying: buffer, layout: .bgr).elements(as: UInt8.self) == [10, 20, 30, 40, 50, 60])
    #expect(try Mat(copying: buffer, layout: .gray).elements(as: UInt8.self) == [22, 52])
    try view.setElement(UInt8(99), at: [1, 0])
    #expect(view.bytesPerRow == 4)
    #expect(try view.element(at: [1, 0]) == UInt8(99))
    #expect(try testPixels(buffer, active: 4, checkPadding: true) == native)
    try setTestPixels(buffer, bytes: Array(repeating: 0, count: 8))
    #expect(try copy.elements(as: UInt8.self) == native)
  }

  @Test func outputAndPoolWriteRespectBothStrides() throws {
    let parent = try Mat(
      rows: 2, cols: 2, channels: 4, elements: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] as [UInt8])
    let region = try parent.region(rows: 0..<2, cols: 1..<2)
    let output = try region.pixelBuffer()
    #expect(CVPixelBufferGetPixelFormatType(output) == kCVPixelFormatType_32BGRA)
    #expect(try testPixels(output, active: 4) == [5, 6, 7, 8, 13, 14, 15, 16])
    let attributes: [CFString: Any] = [
      kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey: 1,
      kCVPixelBufferHeightKey: 2, kCVPixelBufferBytesPerRowAlignmentKey: 64,
      kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
    ]
    var pool: CVPixelBufferPool?
    try #require(CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &pool) == kCVReturnSuccess)
    let source = try #require(pool)
    var destination: CVPixelBuffer?
    try #require(CVPixelBufferPoolCreatePixelBuffer(nil, source, &destination) == kCVReturnSuccess)
    let buffer = try #require(destination)
    let surface = try #require(CVPixelBufferGetIOSurface(buffer)).takeUnretainedValue()
    try setTestPixels(buffer, bytes: Array(repeating: 0, count: 8))
    try region.write(to: buffer, layout: .rgba)
    #expect(try testPixels(buffer, active: 4, checkPadding: true) == [7, 6, 5, 8, 15, 14, 13, 16])
    try region.write(to: buffer)
    #expect(try testPixels(buffer, active: 4, checkPadding: true) == [5, 6, 7, 8, 13, 14, 15, 16])
    // Taking a write lock advances the surface seed. Borrowing and detaching must only read.
    let seed = IOSurfaceGetSeed(surface)
    var wrapped = try Mat(unsafelyWrapping: buffer)
    try wrapped.setElement(UInt8(100), at: [1, 0])
    #expect(IOSurfaceGetSeed(surface) == seed)
    #expect(try testPixels(buffer, active: 4, checkPadding: true) == [5, 6, 7, 8, 13, 14, 15, 16])
    let rgb = try Mat(rows: 2, cols: 1, channels: 3, elements: [1, 2, 3, 4, 5, 6] as [UInt8])
    try rgb.write(to: buffer, layout: .rgb)
    #expect(IOSurfaceGetSeed(surface) != seed)
    #expect(try testPixels(buffer, active: 4, checkPadding: true) == [3, 2, 1, 255, 6, 5, 4, 255])
  }

  @Test func oneComponent() throws {
    let buffer = try testBuffer(kCVPixelFormatType_OneComponent8, width: 2, height: 2)
    try setTestPixels(buffer, bytes: [0, 100, 150, 255])
    let gray = try Mat(copying: buffer)
    #expect(gray.channels == 1)
    #expect(try gray.elements(as: UInt8.self) == [0, 100, 150, 255])
    let view = try Mat(unsafelyWrapping: buffer)
    #expect(try view.elements(as: UInt8.self) == [0, 100, 150, 255])
    #expect(view.bytesPerRow == CVPixelBufferGetBytesPerRow(buffer))
    let output = try view.pixelBuffer()
    #expect(CVPixelBufferGetPixelFormatType(output) == kCVPixelFormatType_OneComponent8)
    #expect(try testPixels(output, active: 2) == [0, 100, 150, 255])
    let color = try Mat(copying: buffer, layout: .rgba)
    #expect(try color.elements(as: UInt8.self) == [
      0, 0, 0, 255, 100, 100, 100, 255, 150, 150, 150, 255, 255, 255, 255, 255,
    ])
    let destination = try testBuffer(kCVPixelFormatType_OneComponent8, width: 2, height: 2)
    try setTestPixels(destination, bytes: [0, 0, 0, 0])
    let bgr = try Mat(
      rows: 2, cols: 2, channels: 3, elements: [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255] as [UInt8])
    try bgr.write(to: destination)
    #expect(try testPixels(destination, active: 2, checkPadding: true) == [29, 150, 76, 255])
  }

  @Test func openCVOutputDetachesFromWrappedPixels() throws {
    let buffer = try testBuffer(kCVPixelFormatType_OneComponent8, width: 2, height: 2)
    try setTestPixels(buffer, bytes: [1, 2, 3, 4])
    var output = try Mat(unsafelyWrapping: buffer)
    let bgr = try Mat(
      rows: 2, cols: 2, channels: 3, elements: [0, 0, 255, 255, 0, 0, 0, 255, 0, 0, 0, 0] as [UInt8])
    try bgr.convert(.bgrToGray, into: &output)
    #expect(try output.elements(as: UInt8.self) == [76, 29, 150, 0])
    #expect(try testPixels(buffer, active: 2, checkPadding: true) == [1, 2, 3, 4])
  }

  @Test func rgbaWhereRegistered() throws {
    let type = kCVPixelFormatType_32RGBA
    let mat = try Mat(rows: 2, cols: 1, channels: 4, elements: [1, 2, 3, 4, 5, 6, 7, 8] as [UInt8])
    // Some SDKs define RGBA without registering it. Exercise the failure and supply a test-only
    // description on those systems so that every system also runs all the positive cases below.
    if CVPixelFormatDescriptionCreateWithPixelFormatType(nil, type) == nil {
      #expect(throws: OpenCVError.self) { try mat.pixelBuffer(pixelFormat: type) }
      let description: [CFString: Any] = [
        kCVPixelFormatName: "Test RGBA", kCVPixelFormatConstant: type, kCVPixelFormatContainsRGB: true,
        kCVPixelFormatContainsAlpha: true, kCVPixelFormatBitsPerBlock: 32, kCVPixelFormatBitsPerComponent: 8,
        kCVPixelFormatBlackBlock: Data([0, 0, 0, 255]),
      ]
      CVPixelFormatDescriptionRegisterDescriptionWithPixelFormatType(description as CFDictionary, type)
    }
    let buffer = try mat.pixelBuffer(pixelFormat: type)
    let rgba: [UInt8] = [3, 2, 1, 4, 7, 6, 5, 8]
    #expect(try testPixels(buffer, active: 4) == rgba)
    #expect(try Mat(unsafelyWrapping: buffer).elements(as: UInt8.self) == rgba)
    #expect(try Mat(copying: buffer, layout: .rgba).elements(as: UInt8.self) == rgba)
    #expect(try Mat(copying: buffer).elements(as: UInt8.self) == [1, 2, 3, 4, 5, 6, 7, 8])
    let pool = try testBuffer(type, width: 1, height: 2)
    try setTestPixels(pool, bytes: Array(repeating: 0, count: 8))
    try mat.write(to: pool, layout: .rgba)
    #expect(try testPixels(pool, active: 4, checkPadding: true) == [1, 2, 3, 4, 5, 6, 7, 8])
  }

  @Test func taggedPremultipliedAlpha() throws {
    let buffer = try testBuffer(kCVPixelFormatType_32BGRA, width: 2, height: 1)
    CVBufferSetAttachment(
      buffer, kCVImageBufferAlphaChannelModeKey, kCVImageBufferAlphaChannelMode_PremultipliedAlpha, .shouldPropagate)
    let bytes: [UInt8] = [128, 64, 32, 128, 0, 0, 0, 0]
    try setTestPixels(buffer, bytes: bytes)
    #expect(try Mat(unsafelyWrapping: buffer).elements(as: UInt8.self) == bytes)
    let copy = try Mat(copying: buffer, layout: .rgba)
    #expect(try copy.elements(as: UInt8.self) == [64, 128, 255, 128, 0, 0, 0, 0])
    try setTestPixels(buffer, bytes: Array(repeating: 0, count: 8))
    try copy.write(to: buffer, layout: .rgba)
    #expect(try testPixels(buffer, active: 8, checkPadding: true) == bytes)
  }

  @Test func lastRegionKeepsBufferAlive() throws {
    weak var original: CVPixelBuffer?
    var view = try autoreleasepool {
      let buffer = try testBuffer(kCVPixelFormatType_32BGRA, width: 1, height: 2)
      try setTestPixels(buffer, bytes: [1, 2, 3, 4, 5, 6, 7, 8])
      original = buffer
      return try Mat(unsafelyWrapping: buffer).region(rows: 1..<2, cols: 0..<1)
    }
    #expect(original != nil)
    #expect(try view.elements(as: UInt8.self) == [5, 6, 7, 8])
    try view.withUnsafeMutableBytes { bytes, _ in bytes[0] = 77 }
    #expect(original == nil)
    #expect(try view.elements(as: UInt8.self) == [77, 6, 7, 8])
  }

  @Test func cannotWriteBackIntoBorrowedPixels() throws {
    let buffer = try testBuffer(kCVPixelFormatType_32BGRA, width: 1, height: 1)
    try setTestPixels(buffer, bytes: [1, 2, 3, 4])
    let view = try Mat(unsafelyWrapping: buffer)
    #expect(throws: OpenCVError.self) { try view.write(to: buffer, layout: .rgba) }
    #expect(try view.elements(as: UInt8.self) == [1, 2, 3, 4])
    let camera = try testBuffer(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, width: 2, height: 2)
    CVBufferSetAttachment(camera, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
    try setTestPixels(camera, plane: 0, bytes: [16, 16, 235, 235])
    try setTestPixels(camera, plane: 1, bytes: [10, 20])
    let planes = try Mat.planes(unsafelyWrapping: camera)
    #expect(throws: OpenCVError.self) { try planes.luma.write(to: camera) }
    #expect(try planes.luma.elements(as: UInt8.self) == [16, 16, 235, 235])
    #expect(try planes.chroma.elements(as: UInt8.self) == [10, 20])
  }

  @Test func errorsLeaveBuffersAlone() throws {
    let mat = try Mat(rows: 2, cols: 1)
    let argb = try testBuffer(kCVPixelFormatType_32ARGB, width: 1, height: 2)
    #expect(throws: OpenCVError.self) { try Mat(copying: argb) }
    #expect(throws: OpenCVError.self) { try Mat(unsafelyWrapping: argb) }
    #expect(throws: OpenCVError.self) { try mat.write(to: argb) }
    #expect(throws: OpenCVError.self) { try mat.pixelBuffer(pixelFormat: kCVPixelFormatType_32ARGB) }
    #expect(throws: OpenCVError.self) { try mat.pixelBuffer(layout: .bgr) }
    #expect(throws: OpenCVError.self) { try Mat(rows: 1, cols: 2, depth: .float32).pixelBuffer() }
    let buffer = try testBuffer(kCVPixelFormatType_32BGRA, width: 1, height: 2)
    let bytes: [UInt8] = [1, 2, 3, 4, 5, 6, 7, 8]
    try setTestPixels(buffer, bytes: bytes)
    #expect(throws: OpenCVError.self) { try Mat.planes(unsafelyWrapping: buffer) }
    #expect(throws: OpenCVError.self) { try Mat(rows: 2, cols: 2).write(to: buffer) }
    #expect(throws: OpenCVError.self) { try mat.write(to: buffer, layout: .rgba) }
    CVBufferSetAttachment(buffer, kCVImageBufferAlphaChannelModeKey, "unknown" as CFString, .shouldPropagate)
    #expect(throws: OpenCVError.self) { try Mat(copying: buffer) }
    #expect(throws: OpenCVError.self) { try mat.write(to: buffer) }
    #expect(try testPixels(buffer, active: 4, checkPadding: true) == bytes)
  }
}
#endif
