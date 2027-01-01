#if canImport(CoreMedia) && canImport(CoreVideo)
import CoreMedia
import CoreVideo
import Foundation
import LegoCV
import Testing
#if canImport(Metal)
import Metal
#endif

private let timing = CMSampleTimingInfo(
  duration: CMTime(value: 1, timescale: 30), presentationTimeStamp: CMTime(value: 42, timescale: 30),
  decodeTimeStamp: .invalid)

@Suite(.checksKeptArguments) struct SampleBufferTests {
  @Test func newBuffersHaveAnIOSurfaceForMetal() throws {
    let mat = try Mat(rows: 4, cols: 4, channels: 4)
    let sample = try mat.sampleBuffer(timing: timing)
    let video = try #require(sample.imageBuffer)
    let bgra = try mat.pixelBuffer()
    let gray = try mat.pixelBuffer(pixelFormat: kCVPixelFormatType_OneComponent8)
    let camera = try mat.pixelBuffer(pixelFormat: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
    for buffer in [bgra, video, gray, camera] {
      #expect(CVPixelBufferGetIOSurface(buffer) != nil)
    }
    #if canImport(Metal)
    if let device = MTLCreateSystemDefaultDevice() {
      var cache: CVMetalTextureCache?
      try #require(CVMetalTextureCacheCreate(nil, nil, device, nil, &cache) == kCVReturnSuccess)
      let textureCache = try #require(cache)
      let inputs: [(CVPixelBuffer, MTLPixelFormat, Int, Int)] = [
        (bgra, .bgra8Unorm, 0, 4), (video, .bgra8Unorm, 0, 4), (gray, .r8Unorm, 0, 4),
        (camera, .r8Unorm, 0, 4), (camera, .rg8Unorm, 1, 2),
      ]
      for (buffer, format, plane, size) in inputs {
        var output: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
          nil, textureCache, buffer, nil, format, size, size, plane, &output)
        try #require(status == kCVReturnSuccess, "Core Video returned \(status) for \(format) on plane \(plane)")
        let metal = try #require(output)
        let texture = try #require(CVMetalTextureGetTexture(metal))
        #expect(texture.pixelFormat == format)
        #expect(texture.width == size && texture.height == size)
      }
    }
    #endif
  }

  @Test func timingAndLayout() throws {
    let rgb = try Mat(rows: 1, cols: 2, channels: 3, elements: [1, 2, 3, 10, 20, 30] as [UInt8])
    let sample = try rgb.sampleBuffer(timing: timing, layout: .rgb)
    #expect(sample.isValid && sample.dataReadiness == .ready)
    #expect(sample.numSamples == 1)
    #expect(sample.presentationTimeStamp == timing.presentationTimeStamp)
    #expect(sample.duration == timing.duration)
    let buffer = try #require(sample.imageBuffer)
    #expect(try testPixels(buffer, active: 8) == [3, 2, 1, 255, 30, 20, 10, 255])
    let copy = try Mat(copying: sample, layout: .rgb)
    try sample.invalidate()
    #expect(try copy.elements(as: UInt8.self) == [1, 2, 3, 10, 20, 30])
    #expect(throws: OpenCVError.self) { try Mat(copying: sample) }
    #expect(throws: OpenCVError.self) { try Mat(unsafelyWrapping: sample) }
  }

  @Test func viewOutlivesSample() throws {
    weak var owner: CMSampleBuffer?
    weak var pixels: CVPixelBuffer?
    var view = try autoreleasepool {
      let gray = try Mat(rows: 2, cols: 2, elements: [1, 2, 3, 4] as [UInt8])
      let sample = try gray.sampleBuffer(timing: timing)
      owner = sample
      pixels = sample.imageBuffer
      return try Mat(unsafelyWrapping: sample)
    }
    #expect(owner == nil)
    #expect(pixels != nil)
    #expect(try view.elements(as: UInt8.self) == [1, 2, 3, 4])
    try view.setElement(UInt8(9), at: [0, 0])
    #expect(pixels == nil)
  }

  @Test func cameraSample() throws {
    let mat = try Mat(rows: 2, cols: 2, elements: [0, 255, 255, 0] as [UInt8])
    let sample = try mat.sampleBuffer(timing: timing, pixelFormat: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
    let buffer = try #require(sample.imageBuffer)
    #expect(try testPixels(buffer, plane: 0, active: 2) == [16, 235, 235, 16])
    #expect(try testPixels(buffer, plane: 1, active: 2) == [128, 128])
    let result = try Mat(copying: sample, layout: .bgr)
    #expect(try result.elements(as: UInt8.self) == [0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0])
    #expect(throws: OpenCVError.self) { try Mat(unsafelyWrapping: sample) }
  }

  @Test func missingOrUnreadyImage() throws {
    let marker = try CMSampleBuffer(
      dataBuffer: nil, formatDescription: nil, numSamples: 0, sampleTimings: [], sampleSizes: [])
    #expect(throws: OpenCVError.self) { try Mat(copying: marker) }
    #expect(throws: OpenCVError.self) { try Mat(unsafelyWrapping: marker) }
    let buffer = try testBuffer(kCVPixelFormatType_32BGRA, width: 1, height: 1)
    let format = try CMVideoFormatDescription(imageBuffer: buffer)
    let waiting = try CMSampleBuffer(
      imageBuffer: buffer, dataReady: false, formatDescription: format, sampleTiming: timing,
      makeDataReadyHandler: { _ in 0 })
    #expect(throws: OpenCVError.self) { try Mat(copying: waiting) }
    #expect(throws: OpenCVError.self) { try Mat(unsafelyWrapping: waiting) }
    #expect(throws: OpenCVError.self) { try Mat().sampleBuffer(timing: timing) }
  }

  @Test func sampleErrorsNameThePublicOperation() throws {
    let image = try Mat(rows: 4, cols: 4)
    let error = #expect(throws: OpenCVError.self) {
      try image.sampleBuffer(timing: timing, pixelFormat: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
    }
    #expect(error?.function == "Mat.sampleBuffer(timing:layout:pixelFormat:)")
    #expect(error?.message.contains("x420") == true)
  }
}
#endif
