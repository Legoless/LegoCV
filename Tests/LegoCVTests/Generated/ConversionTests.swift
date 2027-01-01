import Testing
@testable import LegoCV

/// OpenCV supplies binding-test helpers that exercise a single type at a time.
@Suite(.checksKeptArguments) struct GeneratedConversionTests {
  @Test func primitiveTypesStringsAndArrays() throws {
    let source = try Mat(rows: 2, cols: 2, elements: [UInt8(1), 2, 3, 4])
    let rects = try CV.utils.generateVectorOfRect(2)
    let params = CV.utils.FunctionParams(lambda: 9, sigma: 2.5)
    let copied = try CV.utils.copyMatAndDumpNamedArguments(source, params: params)
    let parts = try [
      CV.utils.dumpBool(true), CV.utils.dumpInt(-8), CV.utils.dumpInt64(5_000_000_000),
      CV.utils.dumpSizeT(5_000_000_000), CV.utils.dumpFloat(0.125), CV.utils.dumpDouble(1.25),
      CV.utils.dumpCString("café"), CV.utils.dumpString("naïve"),
      CV.utils.dumpVectorOfInt([3, -7, 0]), CV.utils.dumpVectorOfDouble([1.25, 2.5]),
      CV.utils.dumpVectorOfRect(rects), CV.utils.dumpVec2i(value: Vec2i(12, 14)),
      CV.utils.dumpRange(.all), CV.utils.dumpInputArray(source), CV.utils.dumpInputArrayOfArrays([source, source]),
      copied.result, CV.utils.testOverloadResolution(2), CV.utils.testOverloadResolution(Rect(x: 1, y: 2, width: 3, height: 4)),
      CV.utils.nested.OriginalClassName.originalName()
    ]
    #expect(try parts.joined(separator: "\n") + "\n" == referenceString("bridges"))
    try expect(copied.dst, matches: "Generated/copy")
    try expect(CV.utils.testAsyncArray(source).get(), matches: "Generated/async")
    #expect(try CV.utils.generateVectorOfRect(0).isEmpty)
    #expect(throws: OpenCVError.self) { try CV.utils.dumpSizeT(-1) }
    #expect(throws: OpenCVError.self) { try CV.utils.dumpVectorOfInt([14, .max]) }
    #expect(throws: OpenCVError.self) { try CV.utils.testRaiseGeneralException() }
  }

  @Test func nestedTypesAndArrayOfStructs() throws {
    typealias Nested = CV.utils.nested.OriginalClassName
    let defaults = try Nested.create()
    let explicit = try Nested.create(params: Nested.Params(intParam: 29, floatParam: 1.25))
    var values = try [Double(defaults.getIntParam()), Double(defaults.getFloatParam()),
                      Double(explicit.getIntParam()), Double(explicit.getFloatParam())]
    for box in try CV.utils.testRotatedRectVector(1, y: 2, w: 3, h: 4, angle: 5) {
      values += [box.center.x, box.center.y, box.size.width, box.size.height, box.angle].map(Double.init)
    }
    try expectNumbers(values, "nested")
  }

  @Test func inoutArraysAndNamedArguments() throws {
    var input = try Mat(rows: 2, cols: 2, elements: [UInt8(1), 2, 3, 4])
    var images = try CV.utils.generateVectorOfMat(2, rows: 3, cols: 5, dtype: .int16)
    var integers = try CV.utils.generateVectorOfInt(7)
    let box = try CV.utils.testRotatedRect(1.5, y: -2, w: 9, h: 4.5, angle: 27)
    let criteria = TermCriteria(type: [.count, .eps], maxCount: 19, epsilon: 0.125)
    let descriptions = try [
      CV.utils.dumpInputOutputArray(&input), CV.utils.dumpInputOutputArrayOfArrays(&images),
      CV.utils.dumpRect(Rect(x: -4, y: 3, width: 11, height: 5)), CV.utils.dumpRotatedRect(box),
      CV.utils.dumpTermCriteria(criteria), CV.utils.testReservedKeywordConversion(12, lambda: -3, from: 7),
    ]
    #expect(try descriptions.joined(separator: "\n") == referenceString("values/inout"))
    try #require(images.count == 2)
    try expect(images[0], matches: "core/firstVectorImage")
    try expect(images[1], matches: "core/secondVectorImage")
    integers.append(try CV.utils.testOverwriteNativeMethod(-13))
    integers.append(try CV.utils.nested.testEchoBooleanFunction(true) ? 1 : 0)
    try expectNumbers(integers.map(Double.init), "values/integerList")
  }

  @Test func deviceEnumsWithAndWithoutAnOpenCLBackend() throws {
    // An empty device needs no hardware. The stub backend throws OpenCLApiCallError
    // for properties that the enabled backend reports as zero for an empty device.
    let reference = try fixture("Generated/device").elements(as: Double.self).map(Int.init)
    let device = try CV.ocl.Device()
    #expect(try device.localMemType().rawValue == reference[0])
    func verify(_ expected: Int, _ read: () throws(OpenCVError) -> Int) {
      do {
        let value = try read()
        #expect(value == expected)
      } catch {
        #expect(error.code == reference[1])
      }
    }
    verify(reference[2]) { () throws(OpenCVError) in try device.globalMemCacheType().rawValue }
    verify(reference[3]) { () throws(OpenCVError) in try device.vendorID().rawValue }
    verify(0) { () throws(OpenCVError) in try device.type().rawValue }
    verify(0) { () throws(OpenCVError) in try device.doubleFPConfig().rawValue }
    verify(0) { () throws(OpenCVError) in try device.executionCapabilities().rawValue }
  }
}
