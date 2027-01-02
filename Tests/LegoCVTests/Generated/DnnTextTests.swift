import Foundation
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct DnnTextTests {
  private func regions(_ model: CV.dnn.TextDetectionModel, _ frame: Mat, _ name: String) throws {
    let (polygons, scores) = try model.detect(frame)
    let (boxes, confidences) = try model.detectTextRectangles(frame)
    #expect(try model.detectPolygons(frame) == polygons)
    #expect(try model.detectRectangles(frame) == boxes)
    #expect(try scores == fixture("dnn/" + name + "Scores").elements(as: Float.self))
    #expect(scores == confidences)
    var points = [Double]()
    for polygon in polygons {
      points.append(Double(polygon.count))
      for point in polygon { points += [Double(point.x), Double(point.y)] }
    }
    try expectNumbers(points, "dnn/" + name + "Points")
    let rotated = boxes.flatMap { [$0.center.x, $0.center.y, $0.size.width, $0.size.height, $0.angle] }
    try expectNumbers(rotated.map(Double.init), "dnn/" + name + "Rotated")
  }

  @Test func eastRejectsTheLowerScoringRegion() throws {
    try withMediaDirectory { directory in
      let first = try CV.dnn.TextDetectionModel_EAST(model: dnnFile(directory, "east.onnx"))
      let second = try CV.dnn.TextDetectionModel_EAST(network: CV.dnn.readNetFromONNX(buffer: dnnBytes("east.onnx")))
      try second.setConfidenceThreshold(0.75).setNMSThreshold(0.375)
      let thresholds = try [
        first.getConfidenceThreshold(), first.getNMSThreshold(), second.getConfidenceThreshold(), second.getNMSThreshold(),
      ]
      try expectNumbers(thresholds.map(Double.init), "dnn/east")
      let peaks = try fixture("dnn/peaks")
      try regions(first, peaks, "east")
      try regions(second, peaks, "strict")
    }
  }

  @Test func dbExpandsContoursByTheSelectedRatio() throws {
    try withMediaDirectory { directory in
      let plain = try CV.dnn.TextDetectionModel_DB(model: dnnFile(directory, "db.onnx"))
      let tuned = try CV.dnn.TextDetectionModel_DB(network: CV.dnn.readNetFromONNX(buffer: dnnBytes("db.onnx")))
      try tuned.setBinaryThreshold(0.375).setPolygonThreshold(0.625).setUnclipRatio(1.25).setMaxCandidates(3)
      var params = [Double]()
      for model in [plain, tuned] {
        params += try [Double(model.getBinaryThreshold()), Double(model.getPolygonThreshold()),
                       model.getUnclipRatio(), Double(model.getMaxCandidates())]
      }
      try expectNumbers(params, "dnn/db")
      let block = try fixture("dnn/block")
      try regions(plain, block, "db")
      try regions(tuned, block, "tuned")
    }
  }

  @Test func greedyAndBeamDecodingAndOrderedRegions() throws {
    try withMediaDirectory { directory in
      let greedy = try CV.dnn.TextRecognitionModel(model: dnnFile(directory, "ctc.onnx"))
      let beam = try CV.dnn.TextRecognitionModel(network: CV.dnn.readNetFromONNX(buffer: dnnBytes("ctc.onnx")))
      try greedy.setVocabulary(["a", "β"]).setDecodeType("CTC-greedy")
      try beam.setDecodeType("CTC-prefix-beam-search").setVocabulary(greedy.getVocabulary())
        .setDecodeOptsCTCPrefixBeamSearch(4, vocPruneSize: 2)
      let letters = try fixture("dnn/letters")
      let regions = [Rect(x: 3, y: 0, width: 3, height: 6), Rect(x: 0, y: 0, width: 3, height: 6)]
      let words = try greedy.recognize(letters, roiRects: regions)
      try #require(words.count == 2)
      let names = try [greedy.getDecodeType(), beam.getDecodeType()]
      let predictions = try [
        greedy.recognize(letters.region(rows: 0..<6, cols: 3..<6)),
        beam.recognize(letters.region(rows: 0..<6, cols: 0..<3)),
      ]
      let record = try names + beam.getVocabulary() + words + predictions
      #expect(try record.joined(separator: "/") == referenceString("dnn/recognition"))
    }
  }

  @Test func wordPieceSeparatesChunksAndJoinsSubwords() throws {
    try withMediaDirectory { directory in
      _ = try dnnFile(directory, "config.json")
      _ = try dnnFile(directory, "tokenizer.json")
      let tokenizer = try CV.dnn.Tokenizer.load(directory.path + "/")
      let single = try tokenizer.encode("Sunny sky!")
      let pair = try tokenizer.encode(chunks: ["Clouds", "Sunny sky!"])
      #expect(try single == fixture("dnn/single").elements(as: Int32.self).map(Int.init))
      #expect(try pair == fixture("dnn/pair").elements(as: Int32.self).map(Int.init))
      #expect(try tokenizer.decode(pair) == referenceString("dnn/decoded"))
    }
  }
}
