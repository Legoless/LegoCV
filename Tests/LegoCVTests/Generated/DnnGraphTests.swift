import CLegoCVTesting
import Foundation
import Testing
@testable import LegoCV

func dnnBytes(_ name: String) throws -> [UInt8] {
  try fixture("dnn/" + name).elements(as: UInt8.self)
}

func dnnFile(_ directory: URL, _ name: String) throws -> String {
  let file = directory.appendingPathComponent(name)
  try Data(dnnBytes(name)).write(to: file)
  return file.path
}

func dnnError<T>(
  _ operation: () throws -> T, sourceLocation: SourceLocation = #_sourceLocation
) throws -> Double {
  let error = try #require(throws: OpenCVError.self, sourceLocation: sourceLocation, performing: operation)
  return Double(error.code)
}

@Suite(.checksKeptArguments) struct DnnGraphTests {
  @Test func onnxFilesAndMemory() throws {
    try withMediaDirectory { directory in
      let path = try dnnFile(directory, "branches.onnx")
      let bytes = try dnnBytes("branches.onnx")
      let nets = try [
        CV.dnn.readNetFromONNX(path), CV.dnn.readNet(path),
        CV.dnn.readNetFromONNX(buffer: bytes, engine: .opencv),
        CV.dnn.readNet("onnx", bufferModel: bytes),
      ]
      for net in nets {
        try net.setInput(fixture("dnn/right"), name: "right")
        try net.setInput(fixture("dnn/left"), name: "left")
        try expect(net.forward(), matches: "dnn/first")
      }
      let tensor = try dnnFile(directory, "tensor.pb")
      try expect(CV.dnn.readTensorFromONNX(tensor), matches: "dnn/tensor")
      var destination = try Mat(rows: 1, cols: 2)
      try CV.dnn.readTensorFromONNX(tensor, into: &destination)
      try expect(destination, matches: "dnn/tensor")
    }
  }

  @Test func onnxInitializersCanUseASeparateWeightsFile() throws {
    try withMediaDirectory { directory in
      _ = try dnnFile(directory, "bias.bin")
      let path = try dnnFile(directory, "external.onnx")
      // Mapping and copying produce identical predictions. Only this test
      // loads a model with external weights, so it accounts for one mapping.
      let before = lcvt_dnn_mapped_views()
      let net = try CV.dnn.readNetFromONNX(path, engine: .opencv, mapExternalData: true)
      #expect(lcvt_dnn_mapped_views() == before + 1)
      try net.setInput(fixture("dnn/left"), name: "values")
      try expect(net.forward(), matches: "dnn/shifted")
    }
  }

  @Test func tfliteAndQuantizedONNX() throws {
    try withMediaDirectory { directory in
      let path = try dnnFile(directory, "relu.tflite")
      let bytes = try dnnBytes("relu.tflite")
      let lite = try CV.dnn.readNetFromTFLite(path, engine: .opencv)
      let input = try fixture("dnn/left")
      try lite.setInput(input, name: "values")
      try expect(lite.forward(), matches: "dnn/positive")
      for net in try [
        CV.dnn.readNet(path), CV.dnn.readNetFromTFLite(buffer: bytes), CV.dnn.readNet("tflite", bufferModel: bytes),
      ] {
        try net.setInput(input)
        try expect(net.forward(), matches: "dnn/positive")
      }

      let net = try CV.dnn.readNetFromONNX(buffer: dnnBytes("quantized.onnx"))
      try net.setInput(input, name: "samples")
      let result = try net.forward(["reconstructed", "codes"])
      try #require(result.count == 2)
      try expect(result[1], matches: "dnn/codes")
      try expect(result[0], matches: "dnn/reconstructed")
      try expectNumbers([lite.getModelFormat().rawValue, net.getModelFormat().rawValue].map(Double.init), "dnn/formats")
    }
  }

  @Test func namedOutputsAndEveryOutputOfASplit() throws {
    let net = try CV.dnn.readNetFromONNX(buffer: dnnBytes("branches.onnx"))
    try net.setInputShape("right", shape: MatShape([1, 6]))
    try net.finalizeNet()
    let a = try fixture("dnn/left"), b = try fixture("dnn/right")
    try net.setInput(b, name: "right")
    try net.setInput(a, name: "left")
    var single = Mat()
    try net.forward(outputName: "delta", into: &single)
    try expect(single, matches: "dnn/intermediate")
    let shapes = try net.getLayerShapes(
      [MatShape([1, 6]), MatShape([1, 6])], netInputTypes: [MatType(.float32), MatType(.float32)], layerId: 0)
    var dimensions: [Int] = []
    for list in [shapes.inLayerShapes, shapes.outLayerShapes] {
      dimensions.append(list.count)
      for shape in list {
        let sizes = try #require(shape.sizes)
        dimensions += [shape.layout.rawValue, shape.C, sizes.count] + sizes
      }
    }
    try expectNumbers(dimensions.map(Double.init), "dnn/shapes")
    let selected = try net.forward(["short", "reverse", "long", "short"])
    let one = try net.forwardOutputs(outputName: "long")
    let groups = try net.forwardAndRetrieve(["short", "reverse", "delta"])
    let all = try net.forwardOutputs()
    try net.setInput(b, name: "left")
    try net.setInput(a, name: "right")
    try expect(net.forward(), matches: "dnn/swapped")
    // Each result must still hold the earlier prediction.
    try #require(selected.count == 4 && one.count == 1 && all.count == 3)
    try #require(groups.map(\.count) == [2, 1, 1])
    for (i, index) in [2, 0, 1, 2].enumerated() {
      try expect(selected[i], matches: "dnn/output\(index)")
    }
    for i in all.indices { try expect(all[i], matches: "dnn/output\(i)") }
    try expect(one[0], matches: "dnn/output1")
    try expect(groups[0][0], matches: "dnn/output2")
    try expect(groups[0][1], matches: "dnn/output1")
    try expect(groups[1][0], matches: "dnn/output0")
    try expect(groups[2][0], matches: "dnn/intermediate")
  }

  private func checkProfile(_ net: CV.dnn.Net, _ name: String) throws {
    let (ticks, timings) = try net.getPerfProfile()
    let (names, timeMs, counts) = try net.getPerfProfileReport()
    #expect(ticks > 0)
    #expect(timings.allSatisfy { $0 >= 0 })
    #expect(Double(ticks) == timings.reduce(0, +))
    let ms = timeMs.compactMap(Double.init)
    try #require(names.count == ms.count && names.count == counts.count && ms.count == timeMs.count)
    #expect(ms == ms.sorted(by: >))
    let rows = zip(names, counts).map { $0 + "/" + $1 }.sorted()
    let report = ([String(timings.count)] + rows).joined(separator: "\n")
    #expect(try report == referenceString("dnn/" + name))
    let layers = try referenceString("dnn/profileLayers").split(separator: "\n")
    try #require(layers.count == timings.count)
    let frequency = try CV.getTickFrequency()
    var expected = [String: (ms: Double, count: Int)]()
    for (layer, duration) in zip(layers, timings) where duration > 0 {
      let fields = layer.split(separator: "/")
      try #require(fields.count == 2)
      let label = name == "detailed" ? "\(fields[0]) (\(fields[1]))" : String(fields[1])
      let old = expected[label] ?? (0, 0)
      expected[label] = (old.0 + duration * 1000 / frequency, old.1 + 1)
    }
    #expect(names.count == expected.count)
    for i in names.indices {
      let row = try #require(expected[names[i]])
      #expect(counts[i] == String(row.count))
      // Each time is printed to three decimal places in milliseconds.
      // Allow half a microsecond plus four ulps for the floating-point sum.
      #expect(abs(ms[i] - row.ms) <= 0.0005 + 4 * row.ms.ulp, "\(names[i]): \(ms[i]) vs \(row.ms)")
    }
  }

  @Test func layerAndTypeProfiles() throws {
    let net = try CV.dnn.readNetFromONNX(buffer: dnnBytes("branches.onnx"))
    let trace = try net.getTracingMode(), profile = try net.getProfilingMode()
    try net.setTracingMode(.op)
    try net.setProfilingMode(.detailed)
    let modes = try [
      net.getModelFormat().rawValue, trace.rawValue, profile.rawValue,
      net.getTracingMode().rawValue, net.getProfilingMode().rawValue,
    ]
    try expectNumbers(modes.map(Double.init), "dnn/modes")
    try net.setTracingMode(.none)
    try net.setInput(fixture("dnn/right"), name: "right")
    try net.setInput(fixture("dnn/left"), name: "left")
    try expect(net.forward(), matches: "dnn/first")
    try checkProfile(net, "detailed")
    try net.printPerfProfile()
    try net.setProfilingMode(.summary)
    try expect(net.forward(), matches: "dnn/first")
    try checkProfile(net, "summary")
    try net.setProfilingMode(.none)
    let disabled = try net.getPerfProfileReport()
    #expect(disabled.names.isEmpty && disabled.timeMs.isEmpty && disabled.counts.isEmpty)
  }

  @Test func attentionUsesThePreviousTokenUntilReset() throws {
    let net = try CV.dnn.readNetFromONNX(buffer: dnnBytes("attention.onnx"))
    try net.enableKVCache()
    try net.reserveKVCache(8)
    func token(_ key: [Float], _ value: [Float]) throws -> Mat {
      let shape = [1, 1, 1, 4]
      try net.setInput(Mat(shape: shape, elements: [Float(1), -2, 0, 1]), name: "query")
      try net.setInput(Mat(shape: shape, elements: key), name: "key")
      try net.setInput(Mat(shape: shape, elements: value), name: "value")
      return try net.forward()
    }
    let k1: [Float] = [1, 1, 0, 1], k2: [Float] = [0, -1, 1, 0]
    let v1: [Float] = [1, 2, -3, 4], v2: [Float] = [5, -1, 3, 7]
    try expect(token(k1, v1), matches: "dnn/prefill")
    // Different Float exponential and multiply-add paths can round the two-token weighted sum.
    try expect(token(k2, v2), matches: "dnn/weighted", Tolerance(maximum: 1e-6, share: 1))
    try net.resetKVCache()
    try expect(token(k2, v2), matches: "dnn/reset")
    try net.disableKVCache()
    try expect(token(k1, v1), matches: "dnn/prefill")
    try expect(token(k2, v2), matches: "dnn/reset")
  }

  @Test func cacheRoutesTheLastOutputToTheNextInput() throws {
    let net = try CV.dnn.readNetFromONNX(buffer: dnnBytes("cache.onnx"))
    let first = try Mat(rows: 1, cols: 3, elements: [Float(1), -3, 5])
    let second = try Mat(rows: 1, cols: 3, elements: [Float(-2), 4, 7])
    try net.enableKVCache()
    try net.setInput(first, name: "step")
    try expect(net.forward(), matches: "dnn/cacheFirst")
    try net.setInput(second, name: "step")
    try expect(net.forward(), matches: "dnn/cacheNext")
    try net.resetKVCache()
    try net.setInput(second, name: "step")
    try expect(net.forward(), matches: "dnn/cacheReset")
    try net.disableKVCache()
    try net.setInput(first, name: "step")
    try net.setInput(second, name: "past_key_values.0")
    try expect(net.forward(), matches: "dnn/cacheExplicit")
  }

  @Test func twoTasksOwnSeparateNetworks() async throws {
    let bytes = try dnnBytes("branches.onnx")
    let left = try fixture("dnn/left"), right = try fixture("dnn/right")
    try await withThrowingTaskGroup(of: Void.self) { tasks in
      for swapped in [false, true] {
        tasks.addTask {
          let net = try CV.dnn.readNetFromONNX(buffer: bytes)
          for _ in 0..<32 {
            try net.setInput(swapped ? right : left, name: "left")
            try net.setInput(swapped ? left : right, name: "right")
            try expect(net.forward(), matches: swapped ? "dnn/swapped" : "dnn/first")
          }
        }
      }
      try await tasks.waitForAll()
    }
  }

  @Test func repeatedNetworksAndNestedResultsAreReleased() throws {
    let bytes = try dnnBytes("branches.onnx")
    try expectNoLeaks {
      for _ in 0..<24 {
        let net = try CV.dnn.readNetFromONNX(buffer: bytes)
        try net.setInput(fixture("dnn/left"), name: "left")
        try net.setInput(fixture("dnn/right"), name: "right")
        let outputs = try net.forwardAndRetrieve(["short", "reverse"])
        try #require(outputs.map(\.count) == [2, 1])
        try expect(outputs[0][1], matches: "dnn/output1")
      }
    }
  }

  @available(*, deprecated)
  @Test func nativeFailuresAreSwiftErrors() throws {
    try withMediaDirectory { directory in
      let damaged: [UInt8] = [8, 8, 7, 9, 10, 1, 1]
      let net = try CV.dnn.readNetFromONNX(buffer: dnnBytes("branches.onnx"))
      let input = try fixture("dnn/left")
      let missing = directory.appendingPathComponent("missing.onnx").path
      let opName = try #require(net.getLayerNames().last)
      try expectNumbers([
        dnnError { try CV.dnn.readNetFromONNX(missing) },
        dnnError { try CV.dnn.readNetFromONNX(buffer: damaged) },
        dnnError { try CV.dnn.readNetFromTFLite(buffer: damaged) },
        dnnError { try net.getLayer("missing") },
        dnnError { try net.forward(outputName: "missing") },
        dnnError { try net.forwardOutputs(outputName: opName) },
        dnnError { try net.setInput(input, name: "missing") },
        dnnError { try net.forwardAsync() },
        dnnError { try net.reserveKVCache(64) },
        dnnError { try net.forward() },
      ], "dnn/errors")
    }
  }

  // OpenCV deprecates the backend selectors but still exports both of them.
  @available(*, deprecated)
  @Test func optionalBackends() throws {
    let targets = try CV.dnn.getAvailableTargets(.opencv).map(\.rawValue)
    let expected = try fixture("Generated/dnn/targets").elements(as: Double.self).map(Int.init)
    // Only some builds register CPU_FP16. Ask the linked C++ library
    // directly for its count so a missing Swift array element cannot pass.
    var count = 0
    try check(lcvt_dnn_target_count(&count))
    try #require((1...expected.count).contains(count))
    #expect(targets == Array(expected.prefix(count)))
    try withMediaDirectory { directory in
      let xml = directory.appendingPathComponent("model.xml").path
      let bin = directory.appendingPathComponent("model.bin").path
      let config = Array("<x/>".utf8), weights: [UInt8] = [8, 8, 7, 9, 10, 1, 1]
      let failures = try [
        #require(throws: OpenCVError.self) { try CV.dnn.readNetFromModelOptimizer(xml, bin: bin) },
        #require(throws: OpenCVError.self) { try CV.dnn.readNetFromModelOptimizer(config, bufferWeights: weights) },
        #require(throws: OpenCVError.self) { try CV.dnn.Net.readFromModelOptimizer(xml, bin: bin) },
        #require(throws: OpenCVError.self) { try CV.dnn.Net.readFromModelOptimizer(config, bufferWeights: weights) },
      ]
      // With plugin loading, the factory reports StsNotImplemented. On iOS
      // the four readers themselves report StsError before any plugin lookup.
      let reference = try fixture("Generated/dnn/openvino").elements(as: Double.self).map(Int.init)
      try #require(reference.count == failures.count + 1)
      let plugin = failures.allSatisfy { $0.function == "createPluginDNNNetworkBackend" }
      let direct = failures.allSatisfy { $0.function == "readFromModelOptimizer" }
      let codes = failures.map(\.code)
      #expect((plugin && codes == Array(reference.dropLast())) ||
              (direct && codes == Array(repeating: reference[4], count: 4)))
      try expectNumbers([
        dnnError { try CV.dnn.getInferenceEngineBackendType() },
        dnnError { try CV.dnn.setInferenceEngineBackendType("NGRAPH") },
        dnnError { try CV.dnn.getInferenceEngineVPUType() },
        dnnError { try CV.dnn.getInferenceEngineCPUType() },
      ], "dnn/unavailable")
      try CV.dnn.resetMyriadDevice()
      try CV.dnn.releaseHDDLPlugin()
    }
  }
}
