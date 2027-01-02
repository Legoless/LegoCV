import Foundation
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct PhotoColorTests {
  private typealias Model = CV.ccm.ColorCorrectionModel

  @Test func fitColorChartsAndReloadAWeightedModel() throws {
    var samples = try fixture("photo/samples")
    let target = try fixture("photo/target")
    let chart = try Model(src: samples, constColor: .macbeth)
    try chart.setInitialMethod(.whiteBalance)
    try chart.setDistance(.cie76)
    try chart.setWeightCoeff(0.5)
    try chart.setMaxCount(20)
    try chart.setEpsilon(0.00001)
    // Double-precision powers and summation of color patches differ in their last bits.
    let floating = Tolerance(maximum: 1e-13, share: 1)
    try expect(chart.compute(), matches: "photo/chart", floating)
    try expect(chart.getWeights(), matches: "photo/chartWeights", floating)

    let simple = try Model(src: samples, colors: target, refColorSpace: .linearSrgb)
    try simple.setLinearization(.identity)
    try simple.setCcmType(.affine)
    try simple.setDistance(.linearRgb)
    try simple.setEpsilon(1e-12)
    try simple.setMaxCount(12000)
    // The downhill solver stops on squared error. The SVD starting points and
    // subsequent simplex steps differ between Accelerate and the Linux solver.
    let fitted = Tolerance(maximum: 2e-6, share: 1)
    try expect(simple.compute(), matches: "photo/affine", fitted)

    let weighted = try Model(src: samples, colors: target, refColorSpace: .linearSrgb,
                             coloredPatchesMask: fixture("photo/coloredMask"))
    try weighted.setColorSpace(.srgb)
    try weighted.setCcmType(.linear)
    try weighted.setDistance(.linearRgb)
    try weighted.setEpsilon(1e-12)
    try weighted.setMaxCount(12000)
    try weighted.setLinearization(.gamma)
    try weighted.setLinearizationGamma(1.75)
    try weighted.setLinearizationDegree(2)
    try weighted.setSaturatedThreshold(0.02, upper: 0.92)
    var weights = try fixture("photo/weights")
    try weighted.setWeightsList(weights)
    try weighted.setRGB(false)
    // Both the constructor and the setter must retain their own pixels.
    try CV.setIdentity(&weights)
    try samples.setElement(0.0, at: [2, 0], channel: 1)
    let matrix = try weighted.compute()
    try expect(matrix, matches: "photo/matrix", fitted)
    let saved = try weighted.getColorCorrectionMatrix()
    #expect(address(saved) != address(matrix))
    try expect(saved, matches: "photo/matrix", fitted)
    try expect(weighted.getSrcLinearRGB(), matches: "photo/linearInput", floating)
    try expect(weighted.getRefLinearRGB(), matches: "photo/linearReference", floating)
    try expect(weighted.getMask(), matches: "photo/patchMask")
    try expect(weighted.getWeights(), matches: "photo/normalizedWeights", floating)
    let input = try fixture("Generated/patch")
    try expect(weighted.correctImage(input), matches: "photo/corrected")
    // The C++ reference verifies that OpenCV 5.1.0 overwrites its linear result.
    try expect(weighted.correctImage(input, isLinear: true), matches: "photo/corrected")

    let file = try FileStorage(filename: "model.yml", flags: [.write, .memory])
    try weighted.write(file)
    let stored = try FileStorage(filename: file.releaseAndGetString(), flags: [.read, .memory])
    let node = try stored.getNode("ColorCorrectionModel")
    let fields = ["gamma", "deg", "shape", "ccm_type", "linear_type", "distance"]
    try expectNumbers(fields.map { try node.getNode($0).real() }, "photo/serialized")
    let restored = try Model()
    try restored.read(node)
    try stored.release()
    try expect(restored.getColorCorrectionMatrix(), matches: "photo/matrix", fitted)
    try expect(restored.correctImage(input, isLinear: true), matches: "photo/restored")
    // Loss is evaluated at the same platform-dependent solution as the matrices above.
    try expectNumbers([chart.getLoss(), simple.getLoss(), weighted.getLoss(), restored.getLoss()],
                      "photo/loss", tolerance: fitted.maximum)
  }

  @Test func independentModelsCanFitConcurrently() async throws {
    let source = try fixture("photo/samples"), colors = try fixture("photo/target")
    try await withThrowingTaskGroup(of: Mat.self) { group in
      for _ in 0..<8 {
        group.addTask {
          let model = try Model(src: source, colors: colors, refColorSpace: .linearSrgb)
          try model.setColorSpace(.srgb)
          try model.setLinearization(.identity)
          try model.setCcmType(.affine)
          try model.setDistance(.linearRgb)
          try model.setMaxCount(12000)
          try model.setEpsilon(1e-12)
          return try model.compute()
        }
      }
      for try await matrix in group {
        // The same squared-error stopping condition and SVD variation as the serial fit.
        try expect(matrix, matches: "photo/affine", Tolerance(maximum: 2e-6, share: 1))
      }
    }
  }

  @Test func unknownColorSpacesThrowBeforeLookup() throws {
    let source = try fixture("photo/samples"), colors = try fixture("photo/target")
    let mask = try fixture("photo/coloredMask")
    for space in [CV.ccm.ColorSpace.other(-1), .other(40), .other(1000)] {
      #expect(throws: OpenCVError.self) { try Model(src: source, colors: colors, refColorSpace: space) }
      #expect(throws: OpenCVError.self) {
        try Model(src: source, colors: colors, refColorSpace: space, coloredPatchesMask: mask)
      }
      #expect(throws: OpenCVError.self) { try Model().setColorSpace(space) }
    }
    #expect(throws: OpenCVError.self) { try Model().setColorSpace(.linearSrgb) }
  }

  /// Evaluating a polynomial reads one `Double` more than its degree from the file's matrix.
  @Test func storedPolynomialsMustMatchTheirDegree() throws {
    let source = try fixture("photo/samples"), colors = try fixture("photo/target"), input = try fixture("Generated/patch")
    for (type, name) in [(CV.ccm.LinearizationType.colorPolyFit, "photo/polynomial"), (.colorLogPolyFit, "photo/logPolynomial")] {
      let model = try Model(src: source, colors: colors, refColorSpace: .linearSrgb)
      try model.setLinearization(type)
      try model.setLinearizationDegree(2)
      _ = try model.compute()
      let file = try FileStorage(filename: "model.yml", flags: [.write, .memory])
      try model.write(file)
      let text = try file.releaseAndGetString()
      func load(_ text: String) throws -> Model {
        let stored = try FileStorage(filename: text, flags: [.read, .memory])
        let model = try Model()
        try model.read(stored.getNode("ColorCorrectionModel"))
        return model
      }
      try expect(model.correctImage(input), matches: name)
      try expect(load(text).correctImage(input), matches: name)
      for (old, new) in [("deg: 2", "deg: 5"), ("deg: 2", "deg: -1"), ("pg:", "px:"), ("dt: d", "dt: f")] {
        try #require(text.contains(old))
        expectError(code: Code.assertion, containing: "validCurve") { _ = try load(text.replacingOccurrences(of: old, with: new)) }
      }
      for degree in [-1, -2] {
        expectError(code: Code.assertion, containing: "arg_deg") { try model.setLinearizationDegree(degree) }
      }
    }
  }

  @Test func emptyModelAndInvalidColorSamples() throws {
    let model = try Model()
    let file = try FileStorage(filename: "empty.yml", flags: [.write, .memory])
    #expect(throws: OpenCVError.self) { try model.write(file) }
    #expect(throws: OpenCVError.self) { try model.getLoss() }
    #expect(throws: OpenCVError.self) { try model.correctImage(fixture("photo/input")) }
    let invalid = try Model(src: fixture("photo/gray"), constColor: .macbeth)
    #expect(throws: OpenCVError.self) { try invalid.compute() }
  }

  @Test func colorTablesAndWeightsUseDoublePrecision() throws {
    let samples = try fixture("photo/samples"), colors = try fixture("photo/target")
    let mask = try fixture("photo/coloredMask"), weights = try fixture("photo/weights")
    let bytes = try Mat(rows: samples.rows, cols: 1, channels: 3)
    let small = try colors.region(rows: 0..<4, cols: 0..<1)
    for invalid in [bytes, small] {
      #expect(throws: OpenCVError.self) { try Model(src: samples, colors: invalid, refColorSpace: .linearSrgb) }
      #expect(throws: OpenCVError.self) {
        try Model(src: samples, colors: invalid, refColorSpace: .linearSrgb, coloredPatchesMask: mask)
      }
    }
    #expect(throws: OpenCVError.self) {
      try Model(src: samples, colors: colors, refColorSpace: .linearSrgb, coloredPatchesMask: weights)
    }
    // The four-argument constructor inverts the mask. Only the shorter constructor can omit it.
    #expect(throws: OpenCVError.self) {
      try Model(src: samples, colors: colors, refColorSpace: .linearSrgb, coloredPatchesMask: Mat())
    }
    let model = try Model(src: samples, colors: colors, refColorSpace: .linearSrgb)
    #expect(throws: OpenCVError.self) { try model.setWeightsList(mask) }
    #expect(throws: OpenCVError.self) { try model.setWeightsList(colors) }
    try model.setWeightsList(weights)
    try model.setWeightsList(Mat())
    #expect(try model.getWeights().isEmpty)
  }
}
