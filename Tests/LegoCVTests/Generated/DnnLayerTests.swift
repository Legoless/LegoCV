import Foundation
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct DnnLayerTests {
  @Test func enumRawValuesRoundTrip() throws {
    try expectMediaEnums([
      CV.dnn.AutoPadding.sameLower, CV.dnn.Reduce2Layer.ReduceType.logSumExp, CV.dnn.ActivationType.geluApprox,
      CV.dnn.NaryEltwiseLayer.Operation.bitwiseXor, CV.dnn.LossReduction.sum, CV.dnn.Backend.opencv,
      CV.dnn.Target.cpuFp16, CV.dnn.TracingMode.op, CV.dnn.ProfilingMode.detailed, CV.dnn.ModelFormat.tflite,
      CV.dnn.ArgKind.temp, CV.dnn.EngineType.ort, CV.dnn.ImagePaddingMode.letterbox, CV.dnn.SoftNMSMethod.gaussian,
    ], "dnn/enums")
  }

  @Test func anEmptyNetworkCannotReportLayerCosts() throws {
    let empty = try CV.dnn.Net()
    let inputs = [MatShape([1, 3, 2, 4])], types = [MatType(.float32)]
    #expect(throws: OpenCVError.self) { try empty.getLayerShapes(inputs, netInputTypes: types, layerId: 0) }
    #expect(throws: OpenCVError.self) { try empty.getFLOPS(inputs, netInputTypes: types) }
    #expect(throws: OpenCVError.self) { try empty.getMemoryConsumption(inputs, netInputTypes: types) }
  }

  @Test func scalarLayerParameters() throws {
    let axis = try CV.dnn.DictValue(i: 1)
    let slope = try CV.dnn.DictValue(p: 0.25)
    let name = try CV.dnn.DictValue(s: "gain")
    var kinds: [Double] = []
    for value in [axis, slope, name] {
      kinds += try [value.isInt(), value.isReal(), value.isString()].map { $0 ? 1 : 0 }
    }
    kinds += try [Double(axis.getIntValue()), slope.getRealValue(idx: 0)]
    try expectNumbers(kinds, "dnn/values")
    #expect(try name.getStringValue() == referenceString("dnn/name"))
  }

  @Test func poolingHonorsStringAndIntegerParameters() throws {
    let net = try CV.dnn.Net(), window = try CV.dnn.LayerParams()
    try window.set("pool", value: CV.dnn.DictValue(s: "ave"))
    try window.set("kernel_size", value: CV.dnn.DictValue(i: 2))
    try window.set("stride", value: CV.dnn.DictValue(i: 2))
    _ = try net.addLayerToPrev("mean", type: "Pooling", dtype: .float32, params: window)
    try net.setInput(Mat(shape: [1, 1, 2, 4], elements: [Float(1), 2, 3, 4, 5, 6, 7, 8]))
    try expect(net.forward(), matches: "dnn/meanPool")
  }

  @Test func scaleUsesBothWeightBlobsAlongTheSpecifiedAxis() throws {
    let net = try CV.dnn.Net(), coefficients = try CV.dnn.LayerParams()
    try coefficients.set("axis", value: CV.dnn.DictValue(i: 2))
    try coefficients.set("bias_term", value: CV.dnn.DictValue(i: 1))
    let scale = try Mat(rows: 1, cols: 3, elements: [Float(2), -3, 4])
    let bias = try Mat(rows: 1, cols: 3, elements: [Float(10), 20, -30])
    try coefficients.setBlobs([scale, bias])
    try #require(coefficients.getBlobs().count == 2)
    _ = try net.addLayerToPrev("affine", type: "Scale", dtype: .float32, params: coefficients)
    try net.setInput(Mat(shape: [1, 2, 3, 1], elements: [Float(1), 2, 3, 4, 5, 6]))
    try expect(net.forward(), matches: "dnn/affine")
  }

  // Exercise the two deprecated getLayer overloads while OpenCV still ships them.
  @available(*, deprecated)
  @Test func buildAndInspectAClassicNetwork() throws {
    let net = try CV.dnn.Net()
    let empty = try net.empty()
    try net.setInputsNames(["values"])
    let activation = try CV.dnn.LayerParams()
    try activation.set("negative_slope", value: CV.dnn.DictValue(p: 0.25))
    let relu = try net.addLayer("leaky", type: "ReLU", dtype: .float32, params: activation)
    try net.connect("", inpPin: "leaky")
    let scale = try CV.dnn.LayerParams()
    try scale.set("axis", value: CV.dnn.DictValue(i: 1))
    var weights = try Mat(rows: 1, cols: 3, elements: [Float(2), 4, 0.5])
    try scale.setBlobs([weights])
    try weights.setElement(Float(-5), at: [0, 0])
    let initial = try #require(scale.getBlobs().first)
    try expect(initial, matches: "dnn/gain")
    let gain = try net.addLayerToPrev("gain", type: "Scale", dtype: .float32, params: scale)
    let output = try net.registerOutput("result", layerId: gain, outputPort: 0)
    let shapes = [MatShape([1, 3, 1, 2])]
    let depths = [MatType(.float32)]
    try net.setInputShape("values", shape: shapes[0])
    try net.setPreferableBackend(.opencv)
    try net.setPreferableTarget(.cpu)
    try net.enableFusion(false)
    try net.enableWinograd(false)
    try net.enableTF32(false)

    let input = try fixture("dnn/values")
    let layer = try net.getLayer(gain)
    try layer.finalize([input], outputs: [input])
    let old = try #require(layer.getBlobs().first)
    try layer.setBlobs([Mat(rows: 1, cols: 3, elements: [Float(3), 0.5, -2])])
    try expect(old, matches: "dnn/layerWeights")
    let updated = try #require(layer.getBlobs().first)
    try expect(updated, matches: "dnn/updatedGain")
    try net.setInput(input, name: "values", scalefactor: 0.5, mean: Scalar(2, 4, 1))
    try expect(net.forward(outputName: "result"), matches: "dnn/scaled")
    try net.setInput(input, name: "values", scalefactor: 0.5, mean: Scalar(2, 4, 1))
    let last = try net.forwardOutputs()
    try #require(last.count == 1)
    try expect(last[0], matches: "dnn/scaled")
    try expect(input, matches: "dnn/values")

    let names = try [
      layer.getName(), layer.getType(), net.getLayer("leaky").getType(),
      net.getLayer(CV.dnn.DictValue(s: "gain")).getName(), net.getLayer(CV.dnn.DictValue(i: relu)).getName(),
    ]
    let lists = try net.getLayerNames() + net.getLayerTypes() + net.getUnconnectedOutLayersNames()
    let description = ([names.joined(separator: ":")] + lists).joined(separator: "/")
    #expect(try description == referenceString("dnn/layers"))
    let memory = try net.getMemoryConsumption(shapes, netInputTypes: depths)
    let ids = try net.getUnconnectedOutLayers()
    try #require(ids.count == 1)
    var info = try [empty ? 1 : 0, net.empty() ? 1 : 0, net.getModelFormat().rawValue]
    info += try [relu, gain, output, net.getLayerId("gain"), net.getLayersCount("ReLU"), ids[0]]
    info += try [layer.getPreferableTarget().rawValue, net.getLayer(0).outputNameToIndex("values")]
    info += try [Int(net.getFLOPS(shapes, netInputTypes: depths)), memory.weights, memory.blobs]
    try expectNumbers(info.map(Double.init), "dnn/network")

    var scratch = Mat()
    try net.setParam(gain, numParam: 0, blob: Mat(rows: 1, cols: 3, elements: [Float(8), -9, 0.125]))
    let snapshot = try net.getParam("gain", numParam: 0)
    try net.getParam("gain", into: &scratch)
    try expect(scratch, matches: "dnn/byNumber")
    try net.setParam("gain", numParam: 0, blob: Mat(rows: 1, cols: 3, elements: [Float(0.5), 4, 7]))
    try expect(snapshot, matches: "dnn/byNumber")
    try expect(net.getParam(gain), matches: "dnn/byName")
    try net.getParam(gain, numParam: 0, into: &scratch)
    try expect(scratch, matches: "dnn/byName")

    try withMediaDirectory { directory in
      let dot = directory.appendingPathComponent("layers.dot")
      let pbtxt = directory.appendingPathComponent("layers.pbtxt")
      try net.dumpToFile(dot.path)
      try net.dumpToPbtxt(pbtxt.path)
      #expect(try net.dump() == referenceString("dnn/dot"))
      #expect(try String(contentsOf: dot, encoding: .utf8) == referenceString("dnn/dot"))
      #expect(try String(contentsOf: pbtxt, encoding: .utf8) == referenceString("dnn/pbtxt"))
    }
  }
}
