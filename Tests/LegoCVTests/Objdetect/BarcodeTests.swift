import Foundation
import LegoCV
import Testing

@Suite(.checksKeptArguments) struct BarcodeTests {
  private typealias Reader = CV.barcode.BarcodeDetector

  private func settings(_ reader: Reader) throws -> [Double] {
    let scales = try reader.getDetectorScales()
    return try [reader.getDownsamplingThreshold(), reader.getGradientThreshold(), Double(scales.count)]
      + scales.map(Double.init)
  }

  private func configure(_ reader: Reader) throws {
    let configured = try reader.setDetectorScales([0.03, 0.06, 0.08]).setGradientThreshold(52)
      .setDownsamplingThreshold(384)
    #expect(configured === reader)
  }

  private func read(_ reader: Reader, _ image: Mat, _ name: String) throws {
    let found = try reader.detect(image)
    try #require(found.result)
    // The rotated bounding box uses Float line intersections even for straight bars.
    let fit = Tolerance(maximum: 3e-5, share: 1)
    try expect(found.points, matches: "barcode/\(name)Points", fit)
    let separate = try reader.decodeWithType(image, points: found.points)
    let payload = try referenceString("barcode/" + name), format = try referenceString("barcode/\(name)Type")
    #expect(separate.result && separate.decodedInfo == [payload] && separate.decodedType == [format])
    let combined = try reader.detectAndDecodeWithType(image)
    #expect(combined.result && combined.decodedInfo == [payload] && combined.decodedType == [format])
    try expect(combined.points, matches: "barcode/\(name)Combined", fit)
  }

  @Test func ean8And13ReportBothTextAndType() throws {
    let reader = try Reader()
    let defaults = try settings(reader)
    try read(reader, fixture("barcode/eight"), "eight")
    try configure(reader)
    try read(reader, fixture("barcode/thirteen"), "thirteen")
    try expectNumbers(defaults + settings(reader), "barcode/settings")
    #expect(throws: OpenCVError.self) { try reader.setDownsamplingThreshold(24) }
    #expect(throws: OpenCVError.self) { try reader.setDetectorScales([]) }
    #expect(throws: OpenCVError.self) { try reader.setGradientThreshold(-1) }
    #expect(throws: OpenCVError.self) { try reader.decodeWithType(fixture("barcode/eight"), points: Mat()) }
  }

  @Test func smallCropUsesTheSuppliedUpsampler() throws {
    try withMediaDirectory { directory in
      let file = directory.appendingPathComponent("upscale.onnx")
      try Data(fixture("models/upsample").elements(as: UInt8.self)).write(to: file)
      let reader = try Reader(superResolutionModelPath: file.path)
      try configure(reader)
      try read(reader, fixture("barcode/thirteen"), "upsampled")
    }
    #expect(throws: OpenCVError.self) { try Reader(superResolutionModelPath: "missing.onnx") }
  }
}
