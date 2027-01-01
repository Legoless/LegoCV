import LegoCV
import Testing

@Suite(.checksKeptArguments) struct QRTests {
  private func detector() throws -> QRCodeDetector {
    try QRCodeDetector().setEpsX(0.18).setEpsY(0.13).setUseAlignmentMarkers(false)
  }

  private func enlarge(_ code: Mat) throws -> Mat {
    let image = try CV.resize(code, dsize: Size(), fx: 6, fy: 6, interpolation: .nearest)
    return try CV.copyMakeBorder(image, top: 22, bottom: 22, left: 22, right: 22, borderType: .constant,
                                 value: Scalar(255))
  }

  @Test func encodeLocateAndReadUTF8() throws {
    var params = try QRCodeEncoder.Params()
    try expectNumbers([Double(params.version), Double(params.correctionLevel.rawValue),
                       Double(params.mode.rawValue), Double(params.structureNumber)], "qr/defaults")
    params.version = 2
    params.correctionLevel = .q
    params.mode = .eci
    try expectMediaEnums([params.mode, params.correctionLevel, QRCodeEncoder.ECIEncodings.utf8], "qr/enums")
    let encoder = try QRCodeEncoder.create(parameters: params)
    let code = try encoder.encode("Café 23")
    var other = Mat()
    try encoder.encode("CODE 42", into: &other)
    try expect(code, matches: "qr/code")
    try expect(other, matches: "qr/second")
    let reader = try detector()
    let image = try enlarge(code)
    let found = try reader.detect(image)
    try #require(found.result)
    try expect(found.points, matches: "qr/points")
    let message = try reader.decode(image, points: found.points)
    #expect(try message.result == referenceString("qr/text"))
    try expect(message.straightCode, matches: "qr/straight")
    try expectNumbers([Double(reader.getEncoding().rawValue)], "qr/encoding")
    let combined = try reader.detectAndDecode(image)
    #expect(try combined.result == referenceString("qr/text"))
    try expect(combined.points, matches: "qr/detected")
    try expect(combined.straightCode, matches: "qr/decoded")
    #expect(throws: OpenCVError.self) { try reader.getEncoding(codeIdx: 1) }
    #expect(throws: OpenCVError.self) { try reader.decode(image, points: Mat()) }
    params.mode = .structuredAppend
    params.structureNumber = 2
    let structured = try QRCodeEncoder.create(parameters: params)
    let parts = try structured.encodeStructuredAppend("FIRST-012345-SECOND-987654")
    try #require(parts.count == 2)
    try expect(parts[0], matches: "qr/firstPart")
    try expect(parts[1], matches: "qr/lastPart")
    #expect(throws: OpenCVError.self) { try structured.encode("ONE") }
  }

  @Test func horizontalToleranceChangesFinderAcceptance() throws {
    let image = try enlarge(fixture("qr/code"))
    let reader = try QRCodeDetector()
    let normal = try reader.detect(image)
    try reader.setEpsX(0.001)
    let narrow = try reader.detect(image)
    try expectNumbers([normal.result ? 1 : 0, narrow.result ? 1 : 0], "qr/epsX")
  }

  @Test func binaryPayloadKeepsEmbeddedZero() throws {
    let code = try QRCodeEncoder.create().encode("a\0b:25")
    try expect(code, matches: "qr/binary")
    let image = try enlarge(code), reader = try detector()
    let raw = try fixture("Generated/qr/binary").elements(as: UInt8.self)
    let combined = try reader.detectAndDecodeBytes(image)
    #expect(combined.result == raw)
    try expect(combined.points, matches: "qr/binaryPoints")
    try expect(combined.straightCode, matches: "qr/binaryStraight")
    let separate = try reader.decodeBytes(image, points: combined.points)
    #expect(separate.result == raw)
    try expect(separate.straightCode, matches: "qr/binaryStraight")
  }

  // Parallel detection can return either order. Sort only by the first x
  // coordinate and apply the same permutation to all three outputs.
  private func verifyPair(_ points: Mat, _ payloads: [[UInt8]], _ images: [Mat],
                          _ location: String, _ text: String, _ pixels: String) throws {
    try #require(points.shape == [2, 4] && points.channels == 2 && images.count == 2 && payloads.count == 2)
    let xy = try points.elements(as: Float.self)
    let order = xy[0] < xy[8] ? [0, 1] : [1, 0]
    let sorted = try order.map { try points.region(rows: $0..<($0 + 1), cols: 0..<4) }
    try expect(CV.vconcat(sorted), matches: "qr/" + location)
    for (i, row) in order.enumerated() {
      let expected = try fixture("Generated/qr/\(text)\(i)").elements(as: UInt8.self)
      #expect(payloads[row] == expected)
      try expect(images[row], matches: "qr/\(pixels)\(i)")
    }
  }

  @Test func multipleCodesAsStringsAndByteArrays() throws {
    let a = try enlarge(fixture("qr/code")), b = try enlarge(fixture("qr/second"))
    let image = try CV.hconcat([a, b]), reader = try detector()
    let found = try reader.detectMulti(image)
    try #require(found.result)
    let text = try reader.decodeMulti(image, points: found.points)
    let bytes = try reader.decodeBytesMulti(image, points: found.points)
    try #require(text.result && bytes.result)
    try verifyPair(found.points, text.decodedInfo.map { Array($0.utf8) }, text.straightCode, "multiPoints", "item", "straight")
    try verifyPair(found.points, bytes.decodedInfo, bytes.straightCode, "multiPoints", "item", "straight")
    let full = try reader.detectAndDecodeMulti(image)
    let raw = try reader.detectAndDecodeBytesMulti(image)
    try #require(full.result && raw.result)
    try verifyPair(full.points, full.decodedInfo.map { Array($0.utf8) }, full.straightCode,
                   "combinedPoints", "combined", "combinedStraight")
    try verifyPair(raw.points, raw.decodedInfo, raw.straightCode, "combinedPoints", "combined", "combinedStraight")
  }

  @Test func straightenACurvedCode() throws {
    let image = try fixture("qr/bent"), reader = try detector()
    let points = try reader.detect(image)
    try #require(points.result)
    // The fitted edge intercept differs by one Float step near pixel 38
    // on Linux arm64. The rectified modules and payload must agree exactly.
    let intercept = Tolerance(maximum: 4e-6, share: 1.0 / 8)
    try expect(points.points, matches: "qr/bentPoints", intercept)
    let separate = try reader.decodeCurved(image, points: points.points)
    #expect(try separate.result == referenceString("qr/text"))
    try expect(separate.straightQrcode, matches: "qr/bentStraight")
    let combined = try reader.detectAndDecodeCurved(image)
    #expect(try combined.result == referenceString("qr/text"))
    try expect(combined.points, matches: "qr/bentCombined", intercept)
    try expect(combined.straightQrcode, matches: "qr/bentDecoded")
  }

  @Test func arucoFinderParametersAndDecoding() throws {
    func values(_ p: QRCodeDetectorAruco.Params) -> [Double] {
      [p.minModuleSizeInPyramid, p.maxRotation, p.maxModuleSizeMismatch, p.maxTimingPatternMismatch,
       p.maxPenalties, p.maxColorsMismatch, p.scaleTimingPatternScore].map(Double.init)
    }
    var settings = try values(QRCodeDetectorAruco().getDetectorParameters())
    var params = try QRCodeDetectorAruco.Params()
    params.minModuleSizeInPyramid = 3.5
    params.maxRotation = 0.29
    params.maxModuleSizeMismatch = 1.65
    let reader = try QRCodeDetectorAruco(params: params)
    settings += try values(reader.getDetectorParameters())
    params.maxTimingPatternMismatch = 2.25
    params.maxPenalties = 0.42
    params.maxColorsMismatch = 0.21
    params.scaleTimingPatternScore = 0.88
    #expect(try reader.setDetectorParameters(params) === reader)
    settings += try values(reader.getDetectorParameters())
    var finder = try reader.getArucoParameters()
    settings.append(finder.adaptiveThreshConstant)
    finder.adaptiveThreshConstant = 5.25
    try reader.setArucoParameters(finder)
    settings.append(try reader.getArucoParameters().adaptiveThreshConstant)
    try expectNumbers(settings, "qr/finder")
    let read = try reader.detectAndDecode(enlarge(fixture("qr/code")))
    #expect(try read.result == referenceString("qr/aruco"))
    try expect(read.points, matches: "qr/arucoPoints")
    try expect(read.straightCode, matches: "qr/arucoStraight")
  }

  @Test func invalidModesAndTextThrowInsteadOfProducingBlankCodes() throws {
    var params = try QRCodeEncoder.Params()
    for mode in [-2, 0, 5, 6, 9, 17] {
      params.mode = .other(mode)
      #expect(throws: OpenCVError.self) { try QRCodeEncoder.create(parameters: params) }
    }
    for (mode, text) in [(QRCodeEncoder.EncodeMode.numeric, "123A"), (.numeric, "0 1"), (.numeric, "１２"),
                         (.alphanumeric, "ABc"), (.alphanumeric, "A\0B"), (.alphanumeric, "A!"),
                         (.kanji, "A"), (.kanji, "AB"), (.kanji, "😀"), (.kanji, "漢1"), (.kanji, "ｱｲ")] {
      params.mode = mode
      let encoder = try QRCodeEncoder.create(parameters: params)
      expectError(code: Code.badArgument, containing: "QR") { _ = try encoder.encode(text) }
    }
  }

  @Test func explicitModesUseTheirOwnAlphabets() throws {
    var params = try QRCodeEncoder.Params()
    for (mode, text, name) in [(QRCodeEncoder.EncodeMode.numeric, "0012945", "numeric"),
                               (.alphanumeric, "0AZ $%*+-./:", "alphanumeric"),
                               (.byte, "A\0B", "byte"), (.kanji, "漢字", "kanji")] {
      params.mode = mode
      let encoder = try QRCodeEncoder.create(parameters: params)
      try expect(encoder.encode(text), matches: "qr/" + name)
    }
  }

  @Test func kanjiEncoderCanBeReusedAfterAConversionError() throws {
    var params = try QRCodeEncoder.Params()
    params.mode = .kanji
    try expectNoLeaks {
      for _ in 0..<12 {
        let encoder = try QRCodeEncoder.create(parameters: params)
        #expect(throws: OpenCVError.self) { try encoder.encode("漢🙂") }
        try expect(encoder.encode("漢字"), matches: "qr/kanji")
      }
    }
  }

  @Test func invalidEncoderSettingsAndBlankInput() throws {
    var params = try QRCodeEncoder.Params()
    params.version = 41
    #expect(throws: OpenCVError.self) { try QRCodeEncoder.create(parameters: params) }
    params.version = 1
    params.correctionLevel = .other(4)
    #expect(throws: OpenCVError.self) { try QRCodeEncoder.create(parameters: params) }
    let reader = try detector()
    var old = try fixture("qr/points"), straight = try fixture("qr/straight")
    let blank = try Mat(rows: 140, cols: 160)
    let content = try reader.detectAndDecode(blank, into: &old, straightCode: &straight)
    #expect(content.isEmpty && old.isEmpty && straight.isEmpty)
  }
}
