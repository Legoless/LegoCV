#if canImport(CoreGraphics) && canImport(ImageIO)
import CoreGraphics
import Foundation
import ImageIO
import LegoCV
import Testing

/// The test pixels come from a data provider, independent of LegoCV's export path.
func testImage(
  _ bytes: [UInt8], width: Int, height: Int, stride: Int, space: CGColorSpace? = nil,
  bits: Int = 8, channels: Int = 4, info: UInt32 = CGImageAlphaInfo.premultipliedLast.rawValue,
  intent: CGColorRenderingIntent = .defaultIntent
) throws -> CGImage {
  let provider = try #require(CGDataProvider(data: Data(bytes) as CFData))
  let colorSpace = try #require(space ?? CGColorSpace(name: CGColorSpace.sRGB))
  return try #require(CGImage(
    width: width, height: height, bitsPerComponent: bits, bitsPerPixel: bits * channels, bytesPerRow: stride,
    space: colorSpace, bitmapInfo: CGBitmapInfo(rawValue: info), provider: provider,
    decode: nil, shouldInterpolate: false, intent: intent))
}

func testImageBytes(_ image: CGImage) throws -> [UInt8] {
  let data = try #require(image.dataProvider?.data) as Data
  let active = image.width * image.bitsPerPixel / 8
  return (0..<image.height).flatMap { row -> [UInt8] in
    let start = row * image.bytesPerRow
    return Array(data[start..<(start + active)])
  }
}

func asymmetricImage() throws -> CGImage {
  let bytes: [UInt8] = (1...6).flatMap { [UInt8($0), 0, 0, 255] }
  return try testImage(bytes, width: 3, height: 2, stride: 12)
}

let uprightPixels: [(CGImagePropertyOrientation, [UInt8])] = [
  (.up, [1, 2, 3, 4, 5, 6]), (.upMirrored, [3, 2, 1, 6, 5, 4]),
  (.down, [6, 5, 4, 3, 2, 1]), (.downMirrored, [4, 5, 6, 1, 2, 3]),
  (.leftMirrored, [1, 4, 2, 5, 3, 6]), (.right, [4, 1, 5, 2, 6, 3]),
  (.rightMirrored, [6, 3, 5, 2, 4, 1]), (.left, [3, 6, 2, 5, 1, 4]),
]

func expectUpright(_ mat: Mat, orientation: CGImagePropertyOrientation, reds: [UInt8]) throws {
  #expect(mat.shape == (orientation.rawValue <= 4 ? [2, 3] : [3, 2]))
  #expect(try mat.elements(as: UInt8.self) == reds.flatMap { [0, 0, $0, 255] })
}

@Suite(.checksKeptArguments) struct CGImageTests {
  @Test(arguments: uprightPixels)
  func orientations(orientation: CGImagePropertyOrientation, reds: [UInt8]) throws {
    let result = try Mat(copying: asymmetricImage(), orientation: orientation)
    try expectUpright(result, orientation: orientation, reds: reds)
  }

  @Test func paddedRowsAndChannelOrder() throws {
    let image = try testImage(
      [255, 0, 0, 255, 222, 222, 222, 222, 0, 0, 255, 255, 222, 222, 222, 222],
      width: 1, height: 2, stride: 8)
    let cases: [(PixelLayout, [UInt8])] = [
      (.gray, [76, 29]), (.bgr, [0, 0, 255, 255, 0, 0]), (.rgb, [255, 0, 0, 0, 0, 255]),
      (.bgra, [0, 0, 255, 255, 255, 0, 0, 255]), (.rgba, [255, 0, 0, 255, 0, 0, 255, 255]),
    ]
    for (layout, expected) in cases {
      let mat = try Mat(copying: image, layout: layout)
      #expect(mat.shape == [2, 1])
      #expect(try mat.elements(as: UInt8.self) == expected)
    }
  }

  @Test func straightAlpha() throws {
    let bytes: [UInt8] = [128, 64, 32, 128, 0, 0, 0, 0]
    let image = try testImage(bytes, width: 2, height: 1, stride: 8)
    let mat = try Mat(copying: image)
    #expect(try mat.elements(as: UInt8.self) == [64, 128, 255, 128, 0, 0, 0, 0])
    #expect(try Mat(copying: image, layout: .rgb).elements(as: UInt8.self) == [255, 128, 64, 0, 0, 0])
    let result = try mat.cgImage()
    #expect(result.alphaInfo == .premultipliedFirst)
    #expect(result.bitmapInfo.contains(.byteOrder32Little))
    #expect(try testImageBytes(result) == [32, 64, 128, 128, 0, 0, 0, 0])
    let rgba = try Mat(rows: 1, cols: 2, channels: 4, elements: [255, 128, 64, 128, 7, 8, 9, 0] as [UInt8])
    let exported = try rgba.cgImage(layout: .rgba)
    #expect(exported.alphaInfo == .premultipliedLast)
    #expect(try testImageBytes(exported) == bytes)
  }

  @Test func grayAndPaddedRegion() throws {
    let image = try testImage(
      [0, 22, 111, 111, 128, 255, 111, 111], width: 2, height: 2, stride: 4,
      space: CGColorSpaceCreateDeviceGray(), channels: 1, info: 0)
    let gray = try Mat(copying: image, layout: .gray)
    #expect(gray.channels == 1)
    #expect(try gray.elements(as: UInt8.self) == [0, 22, 128, 255])
    let region = try gray.region(rows: 0..<2, cols: 1..<2)
    let copied = try region.cgImage()
    #expect(copied.bitsPerPixel == 8)
    #expect(try testImageBytes(copied) == [22, 255])
    let bgra = try Mat(copying: image)
    #expect(bgra.channels == 4)
    #expect(try bgra.elements(as: UInt8.self) == [
      0, 0, 0, 255, 22, 22, 22, 255, 128, 128, 128, 255, 255, 255, 255, 255,
    ])
    let rgb = try Mat(copying: image, layout: .rgb)
    #expect(try rgb.elements(as: UInt8.self) == [0, 0, 0, 22, 22, 22, 128, 128, 128, 255, 255, 255])
    let withAlpha = try testImage(
      [128, 128, 0, 0], width: 2, height: 1, stride: 4, space: CGColorSpaceCreateDeviceGray(), channels: 2)
    #expect(try Mat(copying: withAlpha).elements(as: UInt8.self) == [255, 255, 255, 128, 0, 0, 0, 0])
  }

  @Test func grayImageWithMaskKeepsAlpha() throws {
    let space = CGColorSpaceCreateDeviceGray()
    let gray = try testImage(
      [200, 200, 200, 200], width: 4, height: 1, stride: 4, space: space, channels: 1, info: 0)
    let opacity: [UInt8] = [0, 128, 255, 255]
    let mask = try testImage(opacity, width: 4, height: 1, stride: 4, space: space, channels: 1, info: 0)
    let image = try #require(gray.masking(mask))
    // The mask controls opacity even though the underlying bitmap has no alpha channel.
    for mat in [try Mat(copying: image, layout: .rgba), try Mat(copying: image)] {
      let bytes = try mat.elements(as: UInt8.self)
      try #require(bytes.count == 16)
      let alpha = [bytes[3], bytes[7], bytes[11], bytes[15]]
      #expect(alpha == opacity, "Mask produced alpha \(alpha)")
      #expect(Array(bytes.prefix(4)) == [0, 0, 0, 0])
    }
    // Gray ignores alpha and doesn't blend with black. At half alpha, premultiplying to 8 bits gives 199 or 200.
    let values = try Mat(copying: image, layout: .gray).elements(as: UInt8.self)
    #expect(values == [0, 199, 200, 200] || values == [0, 200, 200, 200], "Gray became \(values)")
  }

  @Test(arguments: [CGColorSpaceCreateDeviceGray(), CGColorSpace(name: CGColorSpace.genericGrayGamma2_2)!])
  func grayKeepsEveryValue(space: CGColorSpace) throws {
    let values = (0...255).map { UInt8($0) }
    let image = try testImage(values, width: 256, height: 1, stride: 256, space: space, channels: 1, info: 0)
    #expect(try Mat(copying: image, layout: .gray).elements(as: UInt8.self) == values)
  }

  @Test func tintedGrayUsesLuminance() throws {
    // Absolute colorimetric rendering keeps the tint of the white point, so gray isn't equal red, green and blue.
    let space = try #require(CGColorSpace(name: CGColorSpace.linearGray))
    let image = try testImage(
      (0...255).map { UInt8($0) }, width: 256, height: 1, stride: 256, space: space, channels: 1, info: 0,
      intent: .absoluteColorimetric)
    let bgr = try Mat(copying: image, layout: .bgr)
    let bytes = try bgr.elements(as: UInt8.self)
    try #require(bytes.count == 768)
    #expect(bytes[762] < bytes[764], "254 was drawn without a tint")
    let gray = try Mat(copying: image, layout: .gray).elements(as: UInt8.self)
    #expect(try gray == bgr.converted(.bgrToGray).elements(as: UInt8.self))
  }

  @Test func threeChannelExports() throws {
    let parent = try Mat(rows: 2, cols: 2, channels: 3, elements: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] as [UInt8])
    let region = try parent.region(rows: 0..<2, cols: 1..<2)
    let bgr = try region.cgImage()
    #expect(try testImageBytes(bgr) == [4, 5, 6, 255, 10, 11, 12, 255])
    #expect(try Mat(copying: bgr, layout: .rgb).elements(as: UInt8.self) == [6, 5, 4, 12, 11, 10])
    let rgb = try region.cgImage(layout: .rgb)
    #expect(try Mat(copying: rgb).elements(as: UInt8.self) == [6, 5, 4, 255, 12, 11, 10, 255])
    #expect(rgb.colorSpace?.name == CGColorSpace.sRGB)
  }

  @Test func displayP3BecomesSRGB() throws {
    let p3 = try #require(CGColorSpace(name: CGColorSpace.displayP3))
    let image = try testImage([180, 90, 120, 255], width: 1, height: 1, stride: 4, space: p3)
    let rgb = try Mat(copying: image, layout: .rgb).elements(as: UInt8.self)
    // P3 to linear sRGB followed by the sRGB transfer curve. ColorSync may round a byte either way.
    try #require(rgb.count == 3)
    #expect(zip(rgb, [193, 83, 120]).allSatisfy { abs(Int($0) - $1) <= 1 })
  }

  @Test func indexedAndSixteenBit() throws {
    let base = try #require(CGColorSpace(name: CGColorSpace.sRGB))
    let palette = try #require(CGColorSpace(indexedBaseSpace: base, last: 1, colorTable: [1, 2, 3, 40, 50, 60]))
    let indexed = try testImage([1, 0], width: 2, height: 1, stride: 2, space: palette, channels: 1, info: 0)
    #expect(try Mat(copying: indexed).elements(as: UInt8.self) == [60, 50, 40, 255, 3, 2, 1, 255])
    let high = try testImage(
      [255, 238, 128, 100, 7, 0, 255, 255], width: 1, height: 1, stride: 8, bits: 16,
      info: CGBitmapInfo.byteOrder16Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue)
    #expect(try Mat(copying: high).elements(as: UInt8.self) == [7, 128, 255, 255])
  }

  @Test func invalidInputs() throws {
    let provider = try #require(CGDataProvider(data: Data([255]) as CFData))
    let mask = try #require(CGImage(
      maskWidth: 1, height: 1, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: 1,
      provider: provider, decode: nil, shouldInterpolate: false))
    #expect(throws: OpenCVError.self) { try Mat(copying: mask) }
    #expect(throws: OpenCVError.self) { try Mat().cgImage() }
    #expect(throws: OpenCVError.self) { try Mat(shape: [2, 3, 4]).cgImage() }
    #expect(throws: OpenCVError.self) { try Mat(rows: 1, cols: 1, channels: 2).cgImage() }
    #expect(throws: OpenCVError.self) { try Mat(rows: 1, cols: 1).cgImage(layout: .bgra) }
    #expect(throws: OpenCVError.self) { try Mat(rows: 1, cols: 1, depth: .uint16).cgImage() }
  }
}
#endif
