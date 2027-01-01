import Testing
@testable import LegoCV

/// Calls that would end the process, because OpenCV reads an index, a list or an empty object
/// without checking it.
@Suite(.checksKeptArguments) struct PreconditionTests {
  func rejected(_ call: () throws -> Void, _ location: SourceLocation = #_sourceLocation) {
    #expect(throws: OpenCVError.self, sourceLocation: location, performing: call)
  }

  @Test func networks() throws {
    let empty = try CV.dnn.Net()
    rejected { _ = try empty.getLayerShapes([], netInputTypes: [], layerId: 0) }
    rejected { _ = try empty.getFLOPS([], netInputTypes: []) }
    rejected { _ = try empty.getMemoryConsumption([], netInputTypes: []) }
    rejected { _ = try empty.getParam(0, numParam: -1) }
    rejected { _ = try empty.registerOutput("out", layerId: 0, outputPort: -9_999_999) }

    let network = try CV.dnn.readNetFromONNX(fixture("Generated/network").elements())
    for index in [-1, 2] {
      rejected { _ = try network.getParam(0, numParam: index) }
      rejected { _ = try network.getParam("gemm", numParam: index) }
      rejected { try network.setParam(0, numParam: index, blob: Mat(rows: 1, cols: 2, depth: .float32)) }
      rejected { try network.setParam("gemm", numParam: index, blob: Mat(rows: 1, cols: 2, depth: .float32)) }
    }
    // The next forward would read bytes as floats.
    rejected { try network.setParam(0, numParam: 0, blob: Mat(rows: 3, cols: 2)) }
    rejected { try network.setParam("gemm", numParam: 0, blob: Mat(rows: 3, cols: 2)) }
    rejected { _ = try network.getLayer(0).finalize([], outputs: []) }
    try network.setInput(Mat(rows: 1, cols: 3, elements: [Float(1), 2, 3]))
    try expect(network.forward(), matches: "Generated/networkOutput")

    let recognition = try CV.dnn.TextRecognitionModel(network: network)
    rejected { _ = try recognition.setDecodeOptsCTCPrefixBeamSearch(10, vocPruneSize: 5) }
    _ = try recognition.setVocabulary(["a", "b"])
    rejected { _ = try recognition.setDecodeOptsCTCPrefixBeamSearch(10, vocPruneSize: 4) }
    _ = try recognition.setDecodeOptsCTCPrefixBeamSearch(10, vocPruneSize: 3)
  }
}
