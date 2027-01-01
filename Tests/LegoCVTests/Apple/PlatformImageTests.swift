#if canImport(UIKit)
import CoreImage
import ImageIO
import LegoCV
import Testing
import UIKit

@MainActor @Suite(.checksKeptArguments) struct UIImageTests {
  @Test func orientationsAndScale() throws {
    let cg = try asymmetricImage()
    // In EXIF order, as in the independent expected pixels for CGImage.
    let orientations: [UIImage.Orientation] = [
      .up, .upMirrored, .down, .downMirrored, .leftMirrored, .right, .rightMirrored, .left,
    ]
    for (ui, (orientation, reds)) in zip(orientations, uprightPixels) {
      let original = UIImage(cgImage: cg, scale: 2, orientation: ui)
      let mat = try Mat(copying: original)
      try expectUpright(mat, orientation: orientation, reds: reds)
      let restored = try mat.uiImage(scale: original.scale)
      #expect(restored.imageOrientation == .up)
      #expect(restored.scale == 2)
      #expect(restored.size == original.size)
      let output = try #require(restored.cgImage)
      #expect(try testImageBytes(output) == reds.flatMap { [0, 0, $0, 255] })
    }
  }

  @Test func ciImageAndRGB() throws {
    let ci = CIImage(cgImage: try testImage([255, 0, 0, 255], width: 1, height: 1, stride: 4))
    let mat = try Mat(copying: UIImage(ciImage: ci), layout: .rgb)
    #expect(try mat.elements(as: UInt8.self) == [255, 0, 0])
    let restored = try mat.uiImage(layout: .rgb)
    #expect(restored.scale == 1)
    #expect(try Mat(copying: restored).elements(as: UInt8.self) == [0, 0, 255, 255])
  }

  @Test func invalidInputs() throws {
    let mat = try Mat(rows: 1, cols: 1)
    #expect(throws: OpenCVError.self) { try Mat(copying: UIImage()) }
    #expect(throws: OpenCVError.self) { try Mat(copying: UIImage(ciImage: CIImage(color: .red))) }
    #expect(throws: OpenCVError.self) { try mat.uiImage(scale: 0) }
    #expect(throws: OpenCVError.self) { try mat.uiImage(scale: .nan) }
  }
}
#endif

#if canImport(AppKit)
import AppKit
import LegoCV
import Testing

@MainActor @Suite(.checksKeptArguments) struct NSImageTests {
  @Test func representationAndScale() throws {
    let original = NSImage(cgImage: try asymmetricImage(), size: NSSize(width: 1.5, height: 1))
    let mat = try Mat(copying: original, layout: .rgb)
    #expect(mat.shape == [2, 3])
    #expect(try mat.elements(as: UInt8.self) == [1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0, 5, 0, 0, 6, 0, 0])
    let restored = try mat.nsImage(layout: .rgb, scale: 2)
    #expect(restored.size == original.size)
    try expectUpright(Mat(copying: restored), orientation: .up, reds: [1, 2, 3, 4, 5, 6])
    #expect(try mat.nsImage().size == NSSize(width: 3, height: 2))
  }

  @Test func invalidInputs() throws {
    let mat = try Mat(rows: 1, cols: 1)
    #expect(throws: OpenCVError.self) { try mat.nsImage(scale: -1) }
    #expect(throws: OpenCVError.self) { try mat.nsImage(scale: .infinity) }
    #expect(throws: OpenCVError.self) { try Mat().nsImage() }
  }
}
#endif
