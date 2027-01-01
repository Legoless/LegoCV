import LegoCV
import Testing

extension PaddedInputTests {
  @Test func arithmeticWithColumnScalars() throws {
    let image = try Mat(rows: 4, cols: 2, channels: 3, elements: [Double](repeating: 3, count: 24))
    let column = try padded(Mat(rows: 4, cols: 1, elements: [Double(1), 2, 4, 8]))
    let expected = try fixture("Generated/layout/arithmetic").elements(as: UInt8.self)
    var offset = 0
    for (a, b) in [(image, column), (column, image)] {
      let results = try [
        CV.add(a, b), CV.subtract(a, b), CV.multiply(a, b), CV.divide(a, b), CV.absdiff(a, b),
        CV.compare(a, b, cmpop: .gt), CV.min(a, b), CV.max(a, b),
        CV.bitwise_and(a, b), CV.bitwise_or(a, b), CV.bitwise_xor(a, b)
      ]
      for (i, result) in results.enumerated() {
        #expect(result.shape == image.shape && result.channels == image.channels)
        #expect(result.depth == (i == 5 ? .uint8 : .float64))
        // Compare the bits so a NaN from a bitwise operation compares equal to itself.
        let bytes = result.withUnsafeBytes { Array($0) }
        #expect(bytes.elementsEqual(expected.dropFirst(offset).prefix(bytes.count)))
        offset += bytes.count
      }
    }
    #expect(offset == expected.count)
  }

  @Test func broadcastWithShapeColumn() throws {
    let input = try Mat(rows: 2, cols: 1, elements: [Int32(2), 4])
    let shape = try Mat(rows: 2, cols: 1, elements: [Int32(2), 3])
    try expect(CV.broadcast(input, shape: padded(shape)), matches: "Generated/layout/broadcast")
    try expect(CV.broadcast(padded(input), shape: shape), matches: "Generated/layout/broadcast")
  }

  @Test(arguments: Mat.Depth.allCases)
  func wideLookupAndBroadcast(_ depth: Mat.Depth) throws {
    let shape = try Mat(rows: 3, cols: 1, elements: [Int32(2), 2, 128])
    let indices = try Mat(rows: 2, cols: 4, elements: [UInt8(0), 7, 63, 127, 128, 129, 247, 255])
    var owner = try Mat(rows: 2, cols: 130, depth: depth)
    let width = 128 * depth.byteCount
    try owner.withUnsafeMutableBytes { data, stride in
      for row in 0..<2 {
        for col in 0..<width {
          let i = row * width + col
          data[row * stride + depth.byteCount + col] = depth == .bool
            ? (i % 3 == 0 ? 1 : 0) : UInt8(truncatingIfNeeded: i * 37 + i / 128)
        }
      }
    }
    let view = try owner.region(rows: 0..<2, cols: 1..<129)
    let reference = try fixture("Generated/layout/wide-\(cvTypeName(view))").elements(as: UInt8.self)
    for table in try [view.copy(), view] {
      let values = try CV.LUT(indices, lut: table)
      #expect(values.shape == [2, 4] && values.depth == depth && values.channels == 1)
      let planes = try CV.broadcast(table, shape: shape)
      #expect(planes.shape == [2, 2, 128] && planes.depth == depth && planes.channels == 1)
      let bytes = planes.withUnsafeBytes { Array($0) } + values.withUnsafeBytes { Array($0) }
      #expect(bytes == reference)
    }
  }

  @Test func customColorsAndHistograms() throws {
    let input = try Mat(rows: 2, cols: 2, elements: [UInt8(0), 17, 45, 99])
    let colors: [UInt8] = (0...255).flatMap { [UInt8(255 - $0), UInt8($0), UInt8(73)] }
    let table = try Mat(rows: 256, cols: 1, channels: 3, elements: colors)
    try expect(CV.applyColorMap(input, userColor: padded(table)), matches: "Generated/layout/colors")

    let bins = try Mat(rows: 8, cols: 1, elements: (1...8).map(Float.init))
    try expect(CV.calcBackProject([input], channels: [0], hist: padded(bins), ranges: [0, 256], scale: 1),
               matches: "Generated/layout/backProject")
    let wide = try Mat(rows: 2, cols: 19, elements: (1...38).map(Float.init))
    for histogram in try [wide, padded(wide)] {
      try expect(CV.calcBackProject([input, input], channels: [0, 1], hist: histogram,
                                    ranges: [0, 128, 0, 128], scale: 1), matches: "Generated/layout/wideHistogram")
    }
  }

  @Test func chessboardAndMarkerPointLists() throws {
    let a = try Mat(rows: 4, cols: 1, channels: 2, elements: [Float(5), 5, 30, 5, 30, 30, 5, 30])
    let b = try Mat(rows: 4, cols: 1, channels: 2, elements: [Float(45), 5, 75, 5, 75, 30, 45, 30])
    let ids = try Mat(rows: 2, cols: 1, elements: [Int32(1), 2])
    let size = Size(width: 2, height: 2)
    let board = try CV.aruco.GridBoard(size: size, markerLength: 1, markerSeparation: 0.3,
                                       dictionary: CV.aruco.getPredefinedDictionary(.dict4x4_50))
    for (corners, indices) in try [([padded(a), b], ids), ([a, b], padded(ids))] {
      let matches = try board.matchImagePoints(corners, detectedIds: indices)
      try expect(matches.objPoints, matches: "Generated/layout/objects")
      try expect(matches.imgPoints, matches: "Generated/layout/points")
      var markers = try Mat(rows: 64, cols: 128, channels: 3)
      try CV.aruco.drawDetectedMarkers(&markers, corners: corners, ids: indices)
      try expect(markers, matches: "Generated/layout/markers")
    }
    var image = try Mat(rows: 64, cols: 128, channels: 3)
    try CV.drawChessboardCorners(&image, patternSize: size, corners: padded(a), patternWasFound: true)
    try expect(image, matches: "Generated/layout/chess")
    image = try Mat(rows: 64, cols: 128, channels: 3)
    let points = try Mat(rows: 4, cols: 1, channels: 2, elements: [Int32(5), 5, 30, 5, 30, 30, 5, 30])
    try CV.aruco.drawDetectedMarkers(&image, corners: [padded(points)])
    try expect(image, matches: "Generated/layout/markerCorners")
  }

  @Test func codeDecoderQuadrangles() throws {
    let input = try Mat(rows: 96, cols: 176)
    let points: [Float] = [10, 10, 70, 10, 70, 70, 10, 70, 96, 10, 156, 10, 156, 70, 96, 70]
    let boxes = try padded(Mat(rows: 2, cols: 4, channels: 2, elements: points))
    let qr = try QRCodeDetector(), barcode = try CV.barcode.BarcodeDetector()
    for (detector, name) in [(qr as GraphicalCodeDetector, "qr"), (barcode, "barcode")] {
      let strings = try detector.decodeMulti(input, points: boxes)
      #expect(strings.decodedInfo.allSatisfy { $0.isEmpty })
      #expect(strings.straightCode.allSatisfy { $0.isEmpty })
      try expectNumbers([strings.result ? 1 : 0, Double(strings.decodedInfo.count), Double(strings.straightCode.count)],
                        "layout/\(name)")
      let bytes = try detector.decodeBytesMulti(input, points: boxes)
      #expect(bytes.decodedInfo.allSatisfy { $0.isEmpty })
      #expect(bytes.straightCode.allSatisfy { $0.isEmpty })
      try expectNumbers([bytes.result ? 1 : 0, Double(bytes.decodedInfo.count), Double(bytes.straightCode.count)],
                        "layout/\(name)")
    }
    let text = try barcode.decode(input, points: boxes)
    let data = try barcode.decodeBytes(input, points: boxes)
    #expect(Array(text.result.utf8) == data.result)
    #expect(text.straightCode.isEmpty && data.straightCode.isEmpty)
    let typed = try barcode.decodeWithType(input, points: boxes)
    #expect(typed.decodedInfo.allSatisfy { $0.isEmpty } && typed.decodedType.allSatisfy { $0.isEmpty })
    try expectNumbers([Double(text.result.utf8.count), Double(text.straightCode.elementCount), typed.result ? 1 : 0,
                       Double(typed.decodedInfo.count), Double(typed.decodedType.count)], "layout/barcodeTypes")
  }

  @Test func refinedQuadCorners() throws {
    let pixels = (0..<(48 * 48)).map { i -> UInt8 in
      let row = i / 48, col = i % 48
      return (row / 8 + col / 8) % 2 == 0 ? 0 : 255
    }
    let image = try Mat(rows: 48, cols: 48, elements: pixels)
    var guesses = try padded(Mat(rows: 2, cols: 1, channels: 2, elements: [Float(15), 16, 32, 31]))
    let found = try CV.find4QuadCornerSubpix(image, corners: &guesses, regionSize: Size(width: 4, height: 4))
    try expectNumbers([found ? 1 : 0], "layout/refined")
    try expect(guesses, matches: "Generated/layout/guesses")
  }
}
