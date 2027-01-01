#if canImport(CoreMedia) && canImport(CoreVideo) && canImport(CoreGraphics)
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import LegoCV
import Testing

@Suite(.checksKeptArguments) struct ImageMemoryTests {
  /// Account for every frame independently. Allocator caches and sanitizer quarantine can keep
  /// resident memory high even after the last object and native allocation have been released.
  @Test func fullHDFrames() throws {
    var source = try Mat(rows: 1080, cols: 1920, channels: 4)
    let last = [1079, 1919]
    try source.setElement(255 as UInt8, at: last, channel: 3)
    for frame in 0..<240 {
      let value = UInt8(frame)
      for channel in 0..<3 { try source.setElement(value, at: last, channel: channel) }
      weak var sample: CMSampleBuffer?
      weak var packed, planar: CVPixelBuffer?
      weak var cgImage: CGImage?
      try expectNoLeaks {
        try autoreleasepool {
          let timing = CMSampleTimingInfo(
            duration: CMTime(value: 1, timescale: 30),
            presentationTimeStamp: CMTime(value: Int64(frame), timescale: 30),
            decodeTimeStamp: .invalid)
          let video = try source.sampleBuffer(timing: timing)
          sample = video
          packed = video.imageBuffer
          let view = try Mat(unsafelyWrapping: video)
          let copy = try Mat(copying: video)
          #expect(try copy.element(at: last) == value)
          let image = try view.cgImage()
          cgImage = image
          let restored = try Mat(copying: image)
          #expect(try restored.element(at: last) == value)
          let camera = try restored.pixelBuffer(pixelFormat: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
          planar = camera
          let planes = try Mat.planes(unsafelyWrapping: camera)
          #expect(try planes.luma.element(at: last) == value)
          let decoded = try Mat(copying: camera)
          #expect(try decoded.element(at: last, channel: 2) == value)
        }
      }
      #expect(sample == nil && packed == nil && planar == nil && cgImage == nil)
    }
  }

  @Test func concurrentReadersAndWriters() async throws {
    let buffer = try testBuffer(kCVPixelFormatType_32BGRA, width: 1, height: 2)
    let expected: [UInt8] = [1, 2, 3, 4, 5, 6, 7, 8]
    try setTestPixels(buffer, bytes: expected)
    let wrapped = try Mat(unsafelyWrapping: buffer)
    try await withThrowingTaskGroup(of: Void.self) { group in
      for i in 0..<64 {
        group.addTask {
          var region = try wrapped.region(rows: 1..<2, cols: 0..<1)
          try region.setElement(UInt8(i), at: [0, 0])
          #expect(try region.element(at: [0, 0]) == UInt8(i))
          let output = try wrapped.pixelBuffer()
          #expect(try testPixels(output, active: 4) == expected)
        }
      }
      try await group.waitForAll()
    }
    #expect(try wrapped.elements(as: UInt8.self) == expected)
    #expect(try testPixels(buffer, active: 4, checkPadding: true) == expected)
  }
}
#endif
