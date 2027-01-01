import Foundation
import LegoCV
import Testing

@Suite(.checksKeptArguments) struct NeuralFeatureTests {
  private func compare(_ model: Feature2D, _ name: String, mask: Mat = Mat()) throws {
    let source = try fixture("input/scene")
    let (keys, descriptors) = try model.detectAndCompute(source, mask: mask)
    #expect(try descriptors.cols == model.descriptorSize())
    // The graphs average scaled pixels. ALIKED and XFeat also normalize
    // Float descriptors, with reduction order depending on SIMD width.
    try expectFeatures(keys, descriptors, norm: model.defaultNorm(), name: name,
                       descriptorTolerance: Tolerance(maximum: 5e-7, share: 1))
  }

  private func settings(_ count: Int, _ threshold: Float, _ size: Size) -> [Double] {
    [Double(count), Double(threshold), Double(size.width), Double(size.height)]
  }

  @Test func diskAndXFeatFromFilesAndMemory() throws {
    let left = try fixture("features/leftMask")
    let diskNet = try fixture("models/disk").elements(as: UInt8.self)
    let xfeatNet = try fixture("models/xfeat").elements(as: UInt8.self)
    let size = Size(width: 32, height: 32)
    try withMediaDirectory { directory in
      let diskPath = directory.appendingPathComponent("disk.onnx")
      let xfeatPath = directory.appendingPathComponent("xfeat.onnx")
      try Data(diskNet).write(to: diskPath)
      try Data(xfeatNet).write(to: xfeatPath)
      let disk = try DISK.create(diskNet, maxKeypoints: 3, scoreThreshold: 0.45, imageSize: Size(width: 48, height: 32))
      var values = try settings(disk.getMaxKeypoints(), disk.getScoreThreshold(), disk.getImageSize())
      try disk.setImageSize(size)
      try disk.setMaxKeypoints(2)
      try disk.setScoreThreshold(0.25)
      values += try settings(disk.getMaxKeypoints(), disk.getScoreThreshold(), disk.getImageSize())
      try compare(disk, "diskMasked", mask: left)
      try compare(DISK.create(diskPath.path, maxKeypoints: 2, scoreThreshold: 0.45, imageSize: size), "diskFile")
      #expect(throws: OpenCVError.self) { try disk.setImageSize(Size(width: 31, height: 32)) }

      let xfeat = try XFeat.create(xfeatPath.path, maxKeypoints: 7, scoreThreshold: 0.57,
                                   inputSize: Size(width: 64, height: 32))
      values += try settings(xfeat.getMaxKeypoints(), xfeat.getScoreThreshold(), xfeat.getInputSize())
      try xfeat.setInputSize(size)
      try xfeat.setMaxKeypoints(3)
      try xfeat.setScoreThreshold(0.65)
      values += try settings(xfeat.getMaxKeypoints(), xfeat.getScoreThreshold(), xfeat.getInputSize())
      try compare(xfeat, "xfeatMasked", mask: left)
      try compare(XFeat.create(xfeatNet, maxKeypoints: 5, inputSize: size), "xfeatBuffer")
      try expectNumbers(values, "features/neural")
      #expect(throws: OpenCVError.self) { try xfeat.setInputSize(Size()) }
    }
  }

  @Test func alikedNormalizedAndRawDescriptors() throws {
    var params = try ALIKED.Params()
    try expectNumbers([Double(params.inputSize.width), Double(params.inputSize.height),
                       params.normalizeDescriptors ? 1 : 0, Double(params.engine.rawValue),
                       Double(params.backend.rawValue), Double(params.target.rawValue)], "features/alikedDefaults")
    try withMediaDirectory { directory in
      let url = directory.appendingPathComponent("aliked.onnx")
      try Data(fixture("models/aliked").elements(as: UInt8.self)).write(to: url)
      params.inputSize = Size(width: 32, height: 32)
      params.engine = .opencv
      // OpenCV 5.1 ignores the mask for ALIKED. All four predictions survive.
      try compare(ALIKED.create(url.path, params: params), "aliked", mask: fixture("features/leftMask"))
      params.normalizeDescriptors = false
      try compare(ALIKED.create(url.path, params: params), "rawAliked")
    }
  }
}
