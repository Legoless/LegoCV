import Foundation
import LegoCV
import Testing

@Suite(.checksKeptArguments) struct FaceTests {
  private func image() throws -> Mat {
    try fixture("input/scene").region(rows: 0..<60, cols: 0..<61).copy()
  }

  private func settings(_ detector: FaceDetectorYN) throws -> [Double] {
    let size = try detector.getInputSize()
    return try [Double(size.width), Double(size.height), Double(detector.getScoreThreshold()),
                Double(detector.getNMSThreshold()), Double(detector.getTopK())]
  }

  @Test func detectAlignExtractAndCompare() throws {
    let image = try image()
    let size = Size(width: image.cols, height: image.rows)
    let yunet = try fixture("models/detector").elements(as: UInt8.self)
    let sface = try fixture("models/recognizer").elements(as: UInt8.self)
    try withMediaDirectory { directory in
      let detection = directory.appendingPathComponent("detector.onnx")
      let recognition = directory.appendingPathComponent("recognizer.onnx")
      try Data(yunet).write(to: detection)
      try Data(sface).write(to: recognition)
      let detector = try FaceDetectorYN.create(detection.path, config: "", inputSize: size)
      var values = try settings(detector)
      let one = try detector.detect(image)
      values.append(Double(one.result))
      try expect(one.faces, matches: "faces/one")
      let recognizer = try FaceRecognizerSF.create(recognition.path, config: "")
      let aligned = try recognizer.alignCrop(image, faceBox: one.faces)
      try expect(aligned, matches: "faces/crop")
      let feature = try recognizer.feature(aligned)
      try expect(feature, matches: "faces/feature")
      let memory = try FaceRecognizerSF.create("onnx", bufferModel: sface, bufferConfig: [])
      var second = Mat()
      try memory.feature(CV.flip(aligned, flipCode: 1), into: &second)
      try expect(second, matches: "faces/reflected")
      let cosine = try recognizer.match(feature, second)
      let distance = try memory.match(feature, second, disType: .normL2)
      // OpenCV normalizes the Float vectors and sums their products. Vectorized
      // reductions can round differently before the final Double result.
      try expectNumbers([cosine, distance], "faces/comparisons", tolerance: 2e-7)
      try expectMediaEnums([FaceRecognizerSF.DisType.cosine, FaceRecognizerSF.DisType.normL2], "faces/metrics")
      // C++ normalizes both inputs in place. Swift callers keep the original vectors.
      try expect(feature, matches: "faces/feature")
      try expect(second, matches: "faces/reflected")
      try recognizer.feature(CV.flip(aligned, flipCode: 1), into: &second)
      try expect(second, matches: "faces/reflected")
      try expect(feature, matches: "faces/feature")

      let buffered = try FaceDetectorYN.create("onnx", bufferModel: yunet, bufferConfig: [],
                                               inputSize: Size(width: 64, height: 64), scoreThreshold: 0.84,
                                               nmsThreshold: 0.32, topK: 12)
      values += try settings(buffered)
      #expect(throws: OpenCVError.self) { try buffered.detect(image) }
      try buffered.setInputSize(size)
      try buffered.setScoreThreshold(0.55)
      try buffered.setNMSThreshold(0.4)
      try buffered.setTopK(3)
      values += try settings(buffered)
      var faces = Mat()
      values.append(Double(try buffered.detect(image, into: &faces)))
      try expect(faces, matches: "faces/suppressed")
      try buffered.setTopK(1)
      values.append(Double(try buffered.detect(image, into: &faces)))
      try expect(faces, matches: "faces/top")
      values.append(Double(try buffered.detect(Mat(), into: &faces)))
      #expect(faces.isEmpty)
      try expectNumbers(values, "faces/detector")
    }
  }

  @Test func aBoundingBoxNeedsFiveLandmarksForAlignment() throws {
    let image = try image()
    let bytes = try fixture("models/recognizer").elements(as: UInt8.self)
    let recognizer = try FaceRecognizerSF.create("onnx", bufferModel: bytes, bufferConfig: [])
    for missing in try [Mat(), Mat(rows: 1, cols: 4, depth: .float32), Mat(rows: 1, cols: 15, depth: .float64)] {
      #expect(throws: OpenCVError.self) { try recognizer.alignCrop(image, faceBox: missing) }
    }
    #expect(throws: OpenCVError.self) { try FaceDetectorYN.create("onnx", bufferModel: [], bufferConfig: [],
                                                                 inputSize: Size(width: 64, height: 64)) }
    #expect(throws: OpenCVError.self) { try FaceRecognizerSF.create("missing.onnx", config: "") }
  }

  @Test func repeatedDetectionAndRecognitionReleaseNetworkAndResultHandles() throws {
    let source = try image()
    let d = try fixture("models/detector").elements(as: UInt8.self)
    let r = try fixture("models/recognizer").elements(as: UInt8.self)
    try expectNoLeaks {
      for _ in 0..<12 {
        let detector = try FaceDetectorYN.create("onnx", bufferModel: d, bufferConfig: [],
                                                 inputSize: Size(width: 61, height: 60))
        let recognizer = try FaceRecognizerSF.create("onnx", bufferModel: r, bufferConfig: [])
        let detection = try detector.detect(source)
        var face = Mat()
        try recognizer.alignCrop(source, faceBox: detection.faces, into: &face)
        try expect(recognizer.feature(face), matches: "faces/feature")
      }
    }
  }
}
