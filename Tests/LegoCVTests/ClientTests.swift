import LegoCV
import Testing

// Keep the public names unambiguous in clients that also use Apple's imaging frameworks.
#if canImport(AVFoundation)
import AVFoundation
import CoreVideo
import SwiftUI
import Vision
#endif

@Suite(.checksKeptArguments) struct ClientTests {
  @Test func typedThrows() throws {
    func firstPixel(_ image: Mat) throws(OpenCVError) -> UInt8 {
      try image.element(at: [0, 0])
    }

    #expect(try firstPixel(Mat(rows: 1, cols: 1, elements: [42 as UInt8])) == 42)
    #expect(throws: OpenCVError.self) { try firstPixel(Mat()) }
  }
}
