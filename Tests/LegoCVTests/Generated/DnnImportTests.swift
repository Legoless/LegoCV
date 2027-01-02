import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct DnnImportTests {
  @Test(arguments: ["unknown.onnx", "missingInput.onnx"])
  func onnxImportFailuresThrowBeforeInference(_ name: String) throws {
    try withMediaDirectory { directory in
      let path = try dnnFile(directory, name)
      let bytes = try dnnBytes(name)
      #expect(throws: OpenCVError.self) { try CV.dnn.readNetFromONNX(path) }
      #expect(throws: OpenCVError.self) { try CV.dnn.readNetFromONNX(path, engine: .opencv, mapExternalData: true) }
      #expect(throws: OpenCVError.self) { try CV.dnn.readNetFromONNX(buffer: bytes) }
      #expect(throws: OpenCVError.self) { try CV.dnn.readNet(path) }
      #expect(throws: OpenCVError.self) { try CV.dnn.readNet("onnx", bufferModel: bytes) }
    }
  }

  @Test(arguments: ["unsupportedLite", "missingLite"])
  func tfliteReportsTheNativeImportError(_ name: String) throws {
    try withMediaDirectory { directory in
      let path = try dnnFile(directory, name + ".tflite")
      let bytes = try dnnBytes(name + ".tflite")
      try expectNumbers([
        dnnError { try CV.dnn.readNetFromTFLite(path) },
        dnnError { try CV.dnn.readNetFromTFLite(buffer: bytes) },
        dnnError { try CV.dnn.readNet(path) },
        dnnError { try CV.dnn.readNet("tflite", bufferModel: bytes) },
      ], "dnn/" + name)
    }
  }

  // The DictValue overload accesses the separate classic layer table.
  @available(*, deprecated)
  @Test func importedGraphsRejectClassicLayersAndLookups() throws {
    let net = try CV.dnn.readNetFromONNX(buffer: dnnBytes("branches.onnx"))
    let names = try net.getLayerNames()
    let params = try CV.dnn.LayerParams()
    #expect(throws: OpenCVError.self) { try net.addLayer("extra", type: "ReLU", dtype: .float32, params: params) }
    #expect(throws: OpenCVError.self) {
      try net.addLayerToPrev("last", type: "ReLU", dtype: .float32, params: params)
    }
    #expect(try net.getLayerId("extra") == -1)
    #expect(try net.getLayerId("last") == -1)
    #expect(try net.getLayerNames() == names)
    try #require(names.count == 3)
    #expect(try net.getLayer(1).getName() == names[1])
    #expect(throws: OpenCVError.self) { try net.getLayer(CV.dnn.DictValue(i: 0)) }
    #expect(throws: OpenCVError.self) { try net.getLayer(CV.dnn.DictValue(i: 1)) }
    #expect(throws: OpenCVError.self) { try net.getLayer(CV.dnn.DictValue(s: "_input")) }
    try net.setInput(fixture("dnn/left"), name: "0")
    try net.setInput(fixture("dnn/right"), name: "1")
    try expect(net.forward(), matches: "dnn/first")
  }

  @Test func invalidInputIndicesLeaveThePreviousValueIntact() throws {
    let net = try CV.dnn.readNetFromTFLite(buffer: dnnBytes("relu.tflite"))
    let other = try fixture("dnn/right")
    try net.setInput(fixture("dnn/left"), name: "values")
    try expect(net.forward(), matches: "dnn/positive")
    for name in ["2", "3x", "0xyz", "positive"] {
      let error = #expect(throws: OpenCVError.self) { try net.setInput(other, name: name) }
      #expect(error?.code == CV.Error.Code.stsObjectNotFound.rawValue)
      try expect(net.forward(), matches: "dnn/positive")
    }
  }

  @Test func halfPrecisionPatternsRespectPaddedRowsAndNumericNames() throws {
    let net = try CV.dnn.readNetFromONNX(buffer: dnnBytes("half.onnx"))
    // Compare FP16 bytes directly, including on platforms without Swift Float16.
    let parent = try fixture("dnn/halfInput")
    let words = parent.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
    let bits = try Mat(rows: 2, cols: 5, elements: words).region(rows: 0..<2, cols: 1..<4)
    let native = try parent.region(rows: 0..<2, cols: 1..<4)
    try #require(bits.bytesPerRow == 10)
    let expected = try fixture("dnn/halfResult")
    func checkOutput() throws {
      let output = try net.forward()
      #expect(output.shape == expected.shape && output.depth == expected.depth)
      #expect(output.withUnsafeBytes { Array($0) } == expected.withUnsafeBytes { Array($0) })
    }
    // "2x" is the actual input name. "0" is the index of the same input.
    // The ownership check makes a packed copy of each borrowed input.
    // Also exercise the production call with the original row stride.
    try Mat.$keptArgumentHandler.withValue(nil) { try net.setInput(bits, name: "2x") }
    try checkOutput()
    try net.setInput(bits, name: "2x")
    try checkOutput()
    try net.setInput(bits.copy(), name: "0")
    try checkOutput()
    try net.setInput(native)
    try checkOutput()
  }
}
