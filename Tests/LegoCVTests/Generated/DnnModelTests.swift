import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct DnnModelTests {
  private func vision() throws -> CV.dnn.Net {
    try CV.dnn.readNetFromONNX(buffer: dnnBytes("vision.onnx"))
  }

  @Test func predictionUsesTheConfiguredPreprocessingAndOutputOrder() throws {
    try withMediaDirectory { directory in
      let model = try CV.dnn.Model(model: dnnFile(directory, "vision.onnx"))
      let configured = try model.setPreferableBackend(.opencv).setPreferableTarget(.cpu)
        .enableWinograd(false).enableTF32(false)
        .setInputSize(Size(width: 4, height: 2)).setInputMean(Scalar(3, 7, 12)).setInputScale(Scalar(0.5, 2, 0.25))
        .setInputCrop(true).setInputSwapRB(true).setOutputNames(["classes", "heat"])
      #expect(configured === model)
      let outputs = try model.predict(fixture("dnn/wide"))
      try #require(outputs.count == 2)
      try expect(outputs[0], matches: "dnn/averages")
      try expect(outputs[1], matches: "dnn/croppedHeat")
    }
    let loaded = try CV.dnn.Model(network: vision())
    try loaded.setInputParams(scale: 0.25, size: Size(width: 4, height: 2), mean: Scalar(3, 9, 1))
    let results = try loaded.predict(fixture("dnn/pixels"))
    try #require(results.count == 2)
    try expect(results[0], matches: "dnn/heat")
    try expect(results[1], matches: "dnn/pooled")
  }

  @Test func classificationWithAndWithoutSoftmax() throws {
    try withMediaDirectory { directory in
      let pixels = try fixture("dnn/pixels")
      let scale = Scalar(1.0 / 32, 1.0 / 32, 1.0 / 32, 1.0 / 32)
      let raw = try CV.dnn.ClassificationModel(model: dnnFile(directory, "vision.onnx"))
      try raw.setOutputNames(["classes"]).setInputSize(4, height: 2).setInputScale(scale)
      let soft = try CV.dnn.ClassificationModel(network: vision())
      try soft.setEnableSoftmaxPostProcessing(true).setOutputNames(["classes"]).setInputScale(scale)
      let score = try raw.classify(pixels), probability = try soft.classify(pixels)
      try expectNumbers([
        raw.getEnableSoftmaxPostProcessing() ? 1 : 0, soft.getEnableSoftmaxPostProcessing() ? 1 : 0,
        Double(score.classId), Double(score.conf), Double(probability.classId),
      ], "dnn/classification")
      // The exponential and the sum of three Float values can round differently across CPUs.
      try expectNumbers([Double(probability.conf)], "dnn/softmax", tolerance: 2e-7)
    }
  }

  @Test func heatmapPeaksAndMissingPoints() throws {
    try withMediaDirectory { directory in
      let pixels = try fixture("dnn/pixels")
      let model = try CV.dnn.KeypointsModel(model: dnnFile(directory, "vision.onnx"))
      let strict = try CV.dnn.KeypointsModel(network: vision())
      for net in [model, strict] {
        try net.setOutputNames(["heat"]).setInputScale(Scalar(1.0 / 32))
      }
      let peaks = try model.estimate(pixels), selected = try strict.estimate(pixels, thresh: 0.85)
      #expect(try peaks.flatMap { [$0.x, $0.y] } == fixture("dnn/keypoints").elements(as: Float.self))
      #expect(try selected.flatMap { [$0.x, $0.y] } == fixture("dnn/threshold").elements(as: Float.self))
    }
  }

  @Test func segmentationChoosesTheLargestChannel() throws {
    try withMediaDirectory { directory in
      let pixels = try fixture("dnn/pixels")
      let segment = try CV.dnn.SegmentationModel(model: dnnFile(directory, "vision.onnx"))
      let swapped = try CV.dnn.SegmentationModel(network: vision())
      try segment.setOutputNames(["heat"])
      try swapped.setOutputNames(["heat"]).setInputSwapRB(true)
      try expect(segment.segment(pixels), matches: "dnn/segments")
      var mask = try Mat(rows: 1, cols: 1, depth: .float32)
      try swapped.segment(pixels, into: &mask)
      try expect(mask, matches: "dnn/swappedSegments")
    }
  }

  @Test func detectionReturnsMatchingLabelsScoresAndBoxes() throws {
    try withMediaDirectory { directory in
      let model = try CV.dnn.DetectionModel(model: dnnFile(directory, "boxes.onnx"))
      let selected = try CV.dnn.DetectionModel(network: CV.dnn.readNetFromONNX(buffer: dnnBytes("boxes.onnx")))
      try selected.setNmsAcrossClasses(true)
      try expectNumbers([model.getNmsAcrossClasses() ? 1 : 0, selected.getNmsAcrossClasses() ? 1 : 0], "dnn/across")
      let frame = try Mat(rows: 16, cols: 32)
      let result = try model.detect(frame)
      #expect(try result.classIds == fixture("dnn/ids").elements(as: Int32.self).map(Int.init))
      #expect(try result.confidences == fixture("dnn/confidence").elements(as: Float.self))
      let boxes = result.boxes.flatMap { [$0.x, $0.y, $0.width, $0.height] }
      #expect(try boxes == fixture("dnn/boxes").elements(as: Int32.self).map(Int.init))
      let (ids, scores, kept) = try selected.detect(frame, confThreshold: 0.75, nmsThreshold: 0.2)
      try #require(ids.count == 1 && scores.count == 1 && kept.count == 1)
      let box = kept[0]
      try expectNumbers([Double(ids[0]), Double(scores[0]), Double(box.x), Double(box.y),
                         Double(box.width), Double(box.height)], "dnn/selected")
    }
  }
}
