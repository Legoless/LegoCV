import CLegoCV
import CLegoCVTesting
import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct CreationTests {
  @Test func zeros() throws {
    let m = try Mat(rows: 4, cols: 5, channels: 3)
    #expect(m.rows == 4 && m.cols == 5 && m.channels == 3 && m.depth == .uint8)
    #expect(m.shape == [4, 5] && m.bytesPerRow == 15 && m.byteStrides == [15, 3])
    #expect(m.elementCount == 60 && !m.isEmpty)
    #expect(try m.elements() == [UInt8](repeating: 0, count: 60))
  }

  @Test func empty() throws {
    let m = Mat()
    #expect(m.isEmpty && m.shape == [] && m.rows == 0 && m.cols == 0 && m.elementCount == 0)
    #expect(m.withUnsafeBytes { $0.count } == 0)
    #expect(try m.elements(as: UInt8.self) == [])
    #expect(try m.copy().isEmpty)
    #expect(try m.region([]).isEmpty && m.region([]).shape == [])
    #expect(try m.reshaped(to: [0, 3]).shape == [0, 3])
    let scalar = try Mat(shape: [], elements: [7 as UInt8])
    #expect(try scalar.region([]).elements() == [7 as UInt8])

    let noRows = try Mat(rows: 0, cols: 5, depth: .float32, channels: 2)
    #expect(noRows.isEmpty && noRows.shape == [0, 5] && noRows.depth == .float32 && noRows.channels == 2)
    #expect(try noRows.copy().shape == [0, 5])
    #expect(try Mat(rows: 0, cols: 5, elements: [Float]()).shape == [0, 5])
  }

  @Test func fromArray() throws {
    let m = try Mat(rows: 2, cols: 3, elements: [1, 2, 3, 4, 5, 6] as [Int16])
    #expect(m.depth == .int16 && m.shape == [2, 3])
    #expect(try m.elements() == [1, 2, 3, 4, 5, 6] as [Int16])
    #expect(try m.element(at: [1, 0]) == 4 as Int16)
  }

  @Test func wrongArguments() {
    expectError(code: Code.unmatchedSizes, containing: "5 elements, but the shape needs 6") {
      _ = try Mat(rows: 2, cols: 3, elements: [UInt8](repeating: 0, count: 5))
    }
    expectError(code: Code.unmatchedSizes, containing: "0 elements") {
      _ = try Mat(rows: 2, cols: 3, elements: [UInt8]())
    }
    expectError(code: Code.outOfRange, containing: "Size -1") { _ = try Mat(rows: -1, cols: 5) }
    // Both negative: the product is positive.
    expectError(code: Code.outOfRange, containing: "Size -2") { _ = try Mat(rows: -2, cols: -3) }
    expectError(code: Code.outOfRange, containing: "Size") { _ = try Mat(rows: .max, cols: 1) }
    expectError(code: Code.outOfRange, containing: "too large") {
      _ = try Mat(shape: [1 << 30, 1 << 30, 1 << 30], depth: .float64)
    }
    expectError(code: Code.outOfRange, containing: "11 dimensions") {
      _ = try Mat(shape: [Int](repeating: 1, count: 11))
    }
    expectError(code: Code.badChannels, containing: "0 channels") { _ = try Mat(rows: 1, cols: 1, channels: 0) }
    expectError(code: Code.badChannels, containing: "129 channels") { _ = try Mat(rows: 1, cols: 1, channels: 129) }
    expectError(code: Code.outOfRange, containing: "32-bit") { _ = try Mat(rows: 1, cols: 1, channels: .max) }
  }

  /// Every way to make a matrix checks its sizes before OpenCV sees them. On Linux
  /// `cv::Mat::zeros(-1, 5, …)` crashes instead of throwing.
  @Test func sizesThatDoNotFit() throws {
    // One size is negative, too large for OpenCV's `int`, or the byte count is more than `Int.max`.
    let shapes: [(shape: [Int], message: String)] = [
      ([-1, 5], "Size -1"), ([5, -1], "Size -1 of dimension 1"), ([2, 3, -4], "Size -4"), ([.min, 1], "Size"),
      ([1 << 31, 1], "Size 2147483648"), ([1, .max], "Size"),
      ([1 << 30, 1 << 30, 1 << 30], "too large"), ([Int(Int32.max), Int(Int32.max), 4], "too large"),
    ]
    let owner = WrappingTests.Owner([UInt8](repeating: 0, count: 16))
    let source = try counting(rows: 4, cols: 4)
    for (shape, message) in shapes {
      expectError(code: Code.outOfRange, containing: message) { _ = try Mat(shape: shape) }
      expectError(code: Code.outOfRange, containing: message) { _ = try Mat(shape: shape, elements: [UInt8]()) }
      expectError(code: Code.outOfRange, containing: message) { _ = try source.reshaped(to: shape) }
      if shape.count == 2 {
        expectError(code: Code.outOfRange, containing: message) {
          _ = try Mat(rows: shape[0], cols: shape[1], depth: .float64, channels: 2)
        }
        expectError(code: Code.outOfRange, containing: message) {
          _ = try Mat(rows: shape[0], cols: shape[1], elements: [Float]())
        }
        expectError(code: Code.outOfRange, containing: message) {
          _ = try Mat(
            wrapping: UnsafeRawBufferPointer(owner.bytes), rows: shape[0], cols: shape[1], bytesPerRow: 16,
            owner: owner)
        }
      }
    }
    // Sizes that fit, but whose bytes don't: 8 bytes in each of 128 channels.
    let huge = Int(Int32.max)
    expectError(code: Code.outOfRange, containing: "too large") {
      _ = try Mat(rows: huge, cols: huge, depth: .float64, channels: 128)
    }
    expectError(code: Code.outOfRange, containing: "too large") {
      _ = try Mat(
        wrapping: UnsafeRawBufferPointer(owner.bytes), rows: huge, cols: huge, depth: .float64, channels: 128,
        owner: owner)
    }
    expectError(code: Code.outOfRange, containing: "too large") {
      _ = try source.reshaped(to: [huge, huge], channels: 128)
    }
    // A region lies inside its matrix, so only its ranges can be wrong.
    for ranges in [[-1..<2, 0..<1], [0..<1, 0..<5], [0..<1, Int.min..<Int.max], [Int.max - 1..<Int.max, 0..<1]] {
      expectError(code: Code.outOfRange, containing: "is outside dimension") { _ = try source.region(ranges) }
    }
  }

  @Test(arguments: [[], [7], [2, 3], [2, 3, 4], [2, 1, 3, 1, 2], [Int](repeating: 2, count: 10)])
  func dimensions(shape: [Int]) throws {
    let count = shape.reduce(1, *)
    let values = (0..<count * 2).map { Int32($0) }
    let m = try Mat(shape: shape, channels: 2, elements: values)
    #expect(m.shape == shape && m.channels == 2 && m.elementCount == count * 2)
    #expect(m.rows == (shape.count > 2 ? -1 : shape.count == 2 ? shape[0] : 1))
    #expect(m.cols == (shape.count > 2 ? -1 : shape.last ?? 1))
    #expect(try m.elements() == values)
    #expect(try m.copy().shape == shape && m.copy().elements() == values)
    #expect(try m.element(at: shape.map { $0 - 1 }, channel: 1) == values.last)
    let firstRow = try m.withRow([Int](repeating: 0, count: max(shape.count - 1, 0)), as: Int32.self) { row in
      row.indices.map { row[$0] }
    }
    #expect(firstRow == Array(values[..<((shape.last ?? 1) * 2)]))
  }
}

@Suite(.checksKeptArguments) struct ElementTypeTests {
  /// Checks that OpenCV sees the type that Swift means, and that values come back unchanged.
  func check<E: MatElement & Equatable>(_ values: [E], name: String) throws {
    #expect(E.depth.byteCount == MemoryLayout<E>.stride)
    let m = try Mat(rows: 1, cols: 2, channels: 2, elements: values)
    #expect(cvTypeName(m) == name + "C2")
    #expect(m.depth == E.depth && m.channels == 2 && m.bytesPerRow == 4 * MemoryLayout<E>.stride)
    #expect(try m.elements() == values)
    #expect(try m.element(at: [0, 1], channel: 1) == values[3])
    #expect(try m.withRow(0, as: E.self) { row in row.indices.map { row[$0] } } == values)

    var changed = try Mat(rows: 1, cols: 2, depth: E.depth, channels: 2)
    try changed.setElement(values[3], at: [0, 1], channel: 1)
    try changed.withMutableRow(0, as: E.self) { row in for i in 0..<3 { row[i] = values[i] } }
    #expect(try changed.elements() == values)
  }

  @Test func swiftTypes() throws {
    try check([0, 1, 127, .max] as [UInt8], name: "CV_8U")
    try check([.min, -1, 1, .max] as [Int8], name: "CV_8S")
    try check([0, 1, 256, .max] as [UInt16], name: "CV_16U")
    try check([.min, -1, 1, .max] as [Int16], name: "CV_16S")
    try check([0, 1, 1 << 31, .max] as [UInt32], name: "CV_32U")
    try check([.min, -1, 1, .max] as [Int32], name: "CV_32S")
    try check([0, 1, 1 << 63, .max] as [UInt64], name: "CV_64U")
    try check([.min, -1, 1, .max] as [Int64], name: "CV_64S")
    #if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))
    try check([-0.5, 1, .infinity, 65504] as [Float16], name: "CV_16F")
    #endif
    try check([-0.5, 1, .infinity, .greatestFiniteMagnitude] as [Float], name: "CV_32F")
    try check([-0.5, 1, .infinity, .pi] as [Double], name: "CV_64F")
    try check([true, false, false, true], name: "CV_Bool")
    let bfloats = [-0.5, 1, .infinity, 3.140625].map { BFloat16($0) }
    #expect(try Mat(rows: 1, cols: 4, elements: bfloats).elements(as: BFloat16.self).map { Float($0) } == [-0.5, 1, .infinity, 3.140625])
    #expect(try cvTypeName(Mat(rows: 1, cols: 4, elements: bfloats)) == "CV_16BFC1")
  }

  /// `CaseIterable` covers every case of ours; a `static_assert` in C++ covers every one of OpenCV's.
  @Test(arguments: Mat.Depth.allCases)
  func everyDepth(depth: Mat.Depth) throws {
    #expect(Mat.Depth(depth.cValue) == depth)
    let m = try Mat(rows: 2, cols: 3, depth: depth, channels: 3)
    #expect(m.depth == depth && m.bytesPerRow == 9 * depth.byteCount)
    #expect(cvTypeName(m).hasSuffix("C3"))
  }

  @Test func codesAreDistinct() throws {
    let names = try Mat.Depth.allCases.map { depth in
      let m = try Mat(rows: 1, cols: 1, depth: depth)
      return cvTypeName(m)
    }
    #expect(Set(names).count == 15)
  }

  @Test func bfloatRoundsLikeOpenCV() {
    let values: [Float] = [
      0, -0.0, 1, 1.00390625, 1.01171875, -1.00390625, .pi, 1e-37, .leastNonzeroMagnitude,
      .greatestFiniteMagnitude, Float(bitPattern: 0x7f7f_7fff), Float(bitPattern: 0x7f7f_8000), .infinity, -.infinity,
    ]
    for value in values { #expect(BFloat16(value).bitPattern == lcvt_bfloat_bits(value), "\(value)") }
    #expect(Float(BFloat16(.nan)).isNaN)
    #expect(Float(BFloat16(1.5)) == 1.5)
  }

  /// OpenCV and outside memory can have any byte in a `bool` matrix. Swift allows only 0 and 1.
  @Test func boolsAreNormalised() throws {
    var m = try Mat(rows: 1, cols: 4, depth: .bool)
    try m.withUnsafeMutableBytes { bytes, _ in bytes.copyBytes(from: [0, 1, 2, 255]) }
    #expect(try m.element(at: [0, 3]) == true)
    #expect(try m.elements() == [false, true, true, true])
    #expect(try m.withRow(0, as: Bool.self) { row in row.indices.map { row[$0] } } == [false, true, true, true])
    #expect(m.withUnsafeBytes { Array($0) } == [0, 1, 2, 255])
    try m.withMutableRow(0, as: Bool.self) { row in row[1] = false }
    #expect(m.withUnsafeBytes { Array($0) } == [0, 0, 1, 1])
  }

  /// Read every byte through every typed path, including a padded row kept alive by its owner.
  @Test func wrappedBoolBytes() throws {
    let bytes = Array(UInt8.min...UInt8.max)
    let owner = WrappingTests.Owner(Array(bytes[..<128]) + [0, 99] + Array(bytes[128...]))
    var image = try Mat(
      wrapping: UnsafeRawBufferPointer(owner.bytes), rows: 2, cols: 64, depth: .bool, channels: 2,
      bytesPerRow: 130, owner: owner)
    let expected = bytes.map { $0 != 0 }
    #expect(try image.elements(as: Bool.self) == expected)
    for i in bytes.indices {
      let flag: Bool = try image.element(at: [i / 128, i % 128 / 2], channel: i % 2)
      #expect(flag == expected[i])
    }
    for r in 0..<2 {
      let row = try image.withRow(r, as: Bool.self) { values in values.indices.map { values[$0] } }
      #expect(row == Array(expected[(r * 128)..<((r + 1) * 128)]))
    }
    let original = image
    try image.withMutableRow(1, as: Bool.self) { row in
      #expect(row.indices.allSatisfy { row[$0] })
      row[0] = false
    }
    #expect(image.withUnsafeBytes { Array($0.suffix(128)) } == [0] + [UInt8](repeating: 1, count: 127))
    #expect(original.withUnsafeBytes { Array($0) } == Array(owner.bytes))
    #expect(Array(owner.bytes.suffix(128)) == Array(bytes[128...]))
  }
}

@Suite(.checksKeptArguments) struct AccessTests {
  @Test func bounds() throws {
    let m = try counting(rows: 3, cols: 4, channels: 2)
    #expect(try m.element(at: [2, 3], channel: 1) == 23 as UInt8)
    for indices in [[3, 0], [0, 4], [-1, 0], [0, -1], [.max, 0], [0, .min]] {
      expectError(code: Code.outOfRange, containing: "out of range") { _ = try m.element(at: indices, as: UInt8.self) }
    }
    for channel in [-1, 2, .max] {
      expectError(code: Code.outOfRange, containing: channel == .max ? "32-bit" : "Channel") {
        _ = try m.element(at: [0, 0], channel: channel, as: UInt8.self)
      }
    }
    for indices in [[], [1], [1, 1, 1]] {
      expectError(code: Code.badArgument, containing: "2 are needed") { _ = try m.element(at: indices, as: UInt8.self) }
    }
    for row in [-1, 3] {
      expectError(code: Code.outOfRange, containing: "out of range") { try m.withRow(row, as: UInt8.self) { _ in } }
    }
    expectError(code: Code.badArgument, containing: "1 are needed") { try m.withRow([0, 0], as: UInt8.self) { _ in } }
    expectError(code: Code.outOfRange, containing: "empty") { _ = try Mat().element(at: [], as: UInt8.self) }
  }

  @Test func wrongType() throws {
    var m = try counting(rows: 2, cols: 2)
    expectError(code: Code.unmatchedFormats, containing: "uint8, not int8") { _ = try m.element(at: [0, 0], as: Int8.self) }
    expectError(code: Code.unmatchedFormats, containing: "uint8, not float32") { _ = try m.elements(as: Float.self) }
    expectError(code: Code.unmatchedFormats, containing: "uint8") { try m.setElement(1 as Float, at: [0, 0]) }
    expectError(code: Code.unmatchedFormats, containing: "uint8") { try m.withRow(0, as: Bool.self) { _ in } }
    #expect(try m.elements() == [0, 1, 2, 3] as [UInt8])
  }

  @Test func rows() throws {
    var m = try counting(rows: 3, cols: 2, channels: 2)
    #expect(try m.withRow(1, as: UInt8.self) { row in (row.count, row[0], row[3]) } == (4, 4, 7))
    try m.withMutableRow(1, as: UInt8.self) { row in for i in row.indices { row[i] += 100 } }
    #expect(try m.elements() == [0, 1, 2, 3, 104, 105, 106, 107, 8, 9, 10, 11] as [UInt8])

    struct Stop: Error {}
    #expect(throws: Stop.self) { try m.withRow(0, as: UInt8.self) { _ in throw Stop() } }
    #expect(throws: Stop.self) { try m.withMutableRow(0, as: UInt8.self) { _ in throw Stop() } }
  }

  @Test func rowsOfManyDimensions() throws {
    var m = try Mat(shape: [2, 3, 4], elements: (0..<24).map { Float($0) })
    #expect(try m.withRow([1, 2], as: Float.self) { row in row.indices.map { row[$0] } } == [20, 21, 22, 23])
    try m.withMutableRow([0, 1], as: Float.self) { row in row[0] = -1 }
    #expect(try m.element(at: [0, 1, 0]) == -1 as Float)
    expectError(code: Code.outOfRange, containing: "dimension 1 of size 3") {
      try m.withRow([0, 3], as: Float.self) { _ in }
    }
  }

  @Test func rawBytesRespectPadding() throws {
    let whole = try counting(rows: 4, cols: 5)
    var region = try whole.region(rows: 1..<4, cols: 2..<5)
    #expect(region.bytesPerRow == 5)
    // Ends with the last pixel, not with the padding, which would be outside the allocation.
    #expect(region.withUnsafeBytes { Array($0) } == [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19])
    try region.withUnsafeMutableBytes { bytes, bytesPerRow in
      #expect(bytes.count == 9 && bytesPerRow == 3)
      bytes[bytesPerRow] = 99
    }
    #expect(try region.elements() == [7, 8, 9, 99, 13, 14, 17, 18, 19] as [UInt8])
    #expect(try whole.elements() == (0..<20).map { UInt8($0) })
  }
}

@Suite(.checksKeptArguments) struct ValueSemanticsTests {
  @Test func copyOnWrite() throws {
    var a = try counting(rows: 2, cols: 2)
    let b = a
    #expect(address(a) == address(b))
    #expect(try allocations { try a.setElement(9 as UInt8, at: [0, 0]) } == 1)
    #expect(try a.elements() == [9, 1, 2, 3] as [UInt8])
    #expect(try b.elements() == [0, 1, 2, 3] as [UInt8])

    let before = address(a)
    #expect(try allocations {
      try a.setElement(8 as UInt8, at: [0, 1])
      try a.withMutableRow(1, as: UInt8.self) { $0[0] = 7 }
      try a.withUnsafeMutableBytes { bytes, _ in bytes[3] = 6 }
    } == 0)
    #expect(address(a) == before)
    #expect(try a.elements() == [9, 8, 7, 6] as [UInt8])
  }

  @Test func writingToARegionLeavesTheOriginalAlone() throws {
    let whole = try counting(rows: 4, cols: 4)
    var region = try whole.region(rows: 1..<3, cols: 1..<3)
    #expect(address(region) == address(whole) + 5)
    #expect(try region.elements() == [5, 6, 9, 10] as [UInt8])
    try region.setElement(0 as UInt8, at: [0, 0])
    #expect(try region.elements() == [0, 6, 9, 10] as [UInt8])
    #expect(region.bytesPerRow == 2)
    #expect(try whole.elements() == (0..<16).map { UInt8($0) })
  }

  @Test func writingToTheOriginalLeavesRegionsAlone() throws {
    var whole = try counting(rows: 4, cols: 4)
    let region = try whole.region(rows: 1..<3, cols: 1..<3)
    let regionOfRegion = try region.region(rows: 1..<2, cols: 0..<2)
    try whole.withUnsafeMutableBytes { bytes, _ in for i in bytes.indices { bytes[i] = 255 } }
    #expect(try region.elements() == [5, 6, 9, 10] as [UInt8])
    #expect(try regionOfRegion.elements() == [9, 10] as [UInt8])
    #expect(try whole.elements() == [UInt8](repeating: 255, count: 16))
  }

  @Test func aRegionThatOutlivesTheOriginalOwnsThePixels() throws {
    func makeRegion() throws -> Mat { try counting(rows: 4, cols: 4).region(rows: 1..<3, cols: 1..<3) }
    var region = try makeRegion()
    #expect(try region.elements() == [5, 6, 9, 10] as [UInt8])
    let before = address(region)
    #expect(try allocations { try region.setElement(0 as UInt8, at: [1, 1]) } == 0)
    #expect(address(region) == before && region.bytesPerRow == 4)
    #expect(try region.elements() == [5, 6, 9, 0] as [UInt8])
    #expect(try region.copy().bytesPerRow == 2)
  }

  /// OpenCV functions can return a header that shares pixels with their input.
  @Test func sharedHeadersFromOpenCVAreNotWrittenThrough() throws {
    var a = try counting(rows: 2, cols: 2)
    let alias = try a.withHandle { handle throws(OpenCVError) in try Mat.makeView { lcvt_alias(handle, &$0) } }
    #expect(address(a) == address(alias))
    try a.setElement(9 as UInt8, at: [0, 0])
    #expect(try alias.elements() == [0, 1, 2, 3] as [UInt8])
    // A returned matrix gets pixels of its own right away.
    let own = try a.withHandle { handle throws(OpenCVError) in try Mat.make { lcvt_alias(handle, &$0) } }
    #expect(address(own) != address(a))
    #expect(try own.elements() == [9, 1, 2, 3] as [UInt8])
  }

  @Test func failedWritesChangeNothing() throws {
    var a = try counting(rows: 2, cols: 2)
    let b = a
    expectError(code: Code.outOfRange, containing: "out of range") { try a.setElement(1 as UInt8, at: [5, 0]) }
    #expect(try a.elements() == b.elements(as: UInt8.self))

    var none = try Mat(rows: 0, cols: 5, depth: .float32)
    expectError(code: Code.outOfRange, containing: "out of range") { try none.setElement(1 as Float, at: [0, 0]) }
    #expect(none.shape == [0, 5] && none.depth == .float32)
  }

  @Test func regions() throws {
    let m = try counting(rows: 4, cols: 5, channels: 2)
    let whole = try m.region(rows: 0..<4, cols: 0..<5)
    #expect(try whole.elements() == m.elements(as: UInt8.self))
    #expect(try m.region(rows: 3..<4, cols: 4..<5).elements() == [38, 39] as [UInt8])
    let none = try m.region(rows: 2..<2, cols: 1..<3)
    #expect(none.isEmpty && none.shape == [0, 2] && none.channels == 2)
    #expect(try none.elements() == [UInt8]())
    #expect(try m.region(rows: 4..<4, cols: 5..<5).isEmpty)

    for (rows, cols) in [(0..<5, 0..<1), (0..<1, 0..<6), (-1..<2, 0..<1), (0..<1, .min ..< .max), (5..<5, 0..<1)] {
      expectError(code: Code.outOfRange, containing: "is outside dimension") { _ = try m.region(rows: rows, cols: cols) }
    }
    expectError(code: Code.badArgument, containing: "1 ranges") { _ = try m.region([0..<1]) }
  }

  @Test func regionsOfManyDimensions() throws {
    let m = try Mat(shape: [3, 4, 5], elements: (0..<60).map { Int32($0) })
    var part = try m.region([1..<3, 1..<3, 2..<4])
    #expect(part.shape == [2, 2, 2] && part.byteStrides == [80, 20, 4] && part.bytesPerRow == 20)
    let expected: [Int32] = [27, 28, 32, 33, 47, 48, 52, 53]
    #expect(try part.elements() == expected)
    #expect(try part.copy().elements() == expected && part.copy().byteStrides == [16, 8, 4])
    #expect(try part.reshaped(to: [4, 2]).elements() == expected)
    #expect(part.withHandle { lcvt_sum($0) } == 320)
    try part.setElement(0 as Int32, at: [1, 1, 1])
    #expect(try m.element(at: [2, 2, 3]) == 53 as Int32)
  }

  @Test func reshape() throws {
    var m = try counting(rows: 4, cols: 6)
    let pixels = try m.reshaped(to: [2, 4], channels: 3)
    #expect(pixels.shape == [2, 4] && pixels.channels == 3 && address(pixels) == address(m))
    #expect(try pixels.element(at: [1, 0], channel: 2) == 14 as UInt8)
    #expect(try m.reshaped(to: [2, 3, 4]).element(at: [1, 2, 3]) == 23 as UInt8)
    #expect(try m.reshaped(to: [24]).shape == [24])
    #expect(try Mat(shape: [], elements: [7 as UInt8]).reshaped(to: [1, 1]).elements() == [7 as UInt8])

    try m.setElement(255 as UInt8, at: [0, 0])
    #expect(try pixels.element(at: [0, 0]) == 0 as UInt8)

    // Both shapes have four rows, a case where cv::Mat::reshape ignores the number of columns.
    for shape in [[4, 5], [4, 7], [5, 5], [0, 6], [24, 2]] {
      expectError(code: Code.unmatchedSizes, containing: "the matrix 24") { _ = try m.reshaped(to: shape) }
    }
    expectError(code: Code.outOfRange, containing: "Size -1") { _ = try m.reshaped(to: [-1, 24]) }
  }

  @Test func reshapeOfAPaddedRegionCopies() throws {
    let whole = try counting(rows: 4, cols: 4)
    let region = try whole.region(rows: 0..<2, cols: 0..<2)
    let line = try region.reshaped(to: [1, 4])
    #expect(try line.elements() == [0, 1, 4, 5] as [UInt8])
    #expect(address(line) != address(whole))
    // Complete rows have no padding between them, so nothing is copied.
    let rows = try whole.region(rows: 1..<3, cols: 0..<4)
    #expect(try address(rows.reshaped(to: [8])) == address(rows))
  }
}

@Suite(.checksKeptArguments) struct WrappingTests {
  /// Owns memory and records when it is released.
  final class Owner: @unchecked Sendable {
    final class Flag: @unchecked Sendable { var isReleased = false }
    let bytes: UnsafeMutableRawBufferPointer
    let flag: Flag
    init(_ values: [UInt8], flag: Flag = Flag()) {
      bytes = .allocate(byteCount: values.count, alignment: 16)
      bytes.copyBytes(from: values)
      self.flag = flag
    }
    deinit {
      flag.isReleased = true
      bytes.deallocate()
    }
  }

  func wrap(_ owner: Owner, rows: Int, cols: Int, bytesPerRow: Int? = nil) throws -> Mat {
    try Mat(wrapping: UnsafeRawBufferPointer(owner.bytes), rows: rows, cols: cols, bytesPerRow: bytesPerRow, owner: owner)
  }

  @Test func sharesTheMemoryAndKeepsTheOwner() throws {
    let flag = Owner.Flag()
    var region: Mat?
    do {
      let owner = Owner((0..<12).map { UInt8($0) }, flag: flag)
      let m = try wrap(owner, rows: 3, cols: 3, bytesPerRow: 4)
      #expect(address(m) == UInt(bitPattern: owner.bytes.baseAddress) && m.bytesPerRow == 4)
      #expect(try m.elements() == [0, 1, 2, 4, 5, 6, 8, 9, 10] as [UInt8])
      region = try m.region(rows: 1..<3, cols: 1..<2)
    }
    #expect(!flag.isReleased)
    #expect(try region?.elements() == [5, 9] as [UInt8])
    region = nil
    #expect(flag.isReleased)
  }

  @Test func writingCopies() throws {
    let owner = Owner([0, 1, 2, 3])
    var m = try wrap(owner, rows: 2, cols: 2)
    try m.setElement(9 as UInt8, at: [0, 0])
    #expect(try m.elements() == [9, 1, 2, 3] as [UInt8])
    #expect(Array(owner.bytes) == [0, 1, 2, 3])

    // A destination of the right size that is outside memory is replaced, not overwritten.
    var destination = try wrap(owner, rows: 2, cols: 2)
    try Mat(rows: 2, cols: 2, channels: 3).convert(.bgrToGray, into: &destination)
    #expect(try destination.elements() == [0, 0, 0, 0] as [UInt8])
    #expect(Array(owner.bytes) == [0, 1, 2, 3])
  }

  @Test func writingReleasesTheOwner() throws {
    let flag = Owner.Flag()
    var m = try wrap(Owner([0, 1, 2, 3], flag: flag), rows: 2, cols: 2)
    #expect(!flag.isReleased)
    try m.setElement(9 as UInt8, at: [0, 0])
    #expect(flag.isReleased)
  }

  @Test func wrongArgumentsReleaseTheOwnerOnce() throws {
    let flag = Owner.Flag()
    do {
      let owner = Owner([UInt8](repeating: 0, count: 16), flag: flag)
      expectError(code: Code.unmatchedSizes, containing: "16 bytes are too few") { _ = try wrap(owner, rows: 5, cols: 4) }
      expectError(code: Code.unmatchedSizes, containing: "16 bytes are too few") {
        _ = try wrap(owner, rows: 3, cols: 2, bytesPerRow: 8)
      }
      expectError(code: Code.badStep, containing: "3 bytes per row") { _ = try wrap(owner, rows: 2, cols: 4, bytesPerRow: 3) }
      expectError(code: Code.badStep, containing: "-4 bytes per row") { _ = try wrap(owner, rows: 2, cols: 4, bytesPerRow: -4) }
      expectError(code: Code.outOfRange, containing: "Size") { _ = try wrap(owner, rows: 1, cols: .max) }
      expectError(code: Code.unmatchedSizes, containing: "too few") { _ = try wrap(owner, rows: 1 << 30, cols: 1, bytesPerRow: 1 << 60) }
      expectError(code: Code.badArgument, containing: "aligned") {
        _ = try Mat(wrapping: UnsafeRawBufferPointer(rebasing: owner.bytes[1...]), rows: 1, cols: 2, depth: .float32, owner: owner)
      }
      expectError(code: Code.badStep, containing: "5 bytes per row") {
        _ = try Mat(wrapping: UnsafeRawBufferPointer(owner.bytes), rows: 2, cols: 1, depth: .float32, bytesPerRow: 5, owner: owner)
      }
      #expect(!flag.isReleased)
      // Three rows of two bytes with a stride of 7 end exactly at byte 16.
      #expect(try wrap(owner, rows: 3, cols: 2, bytesPerRow: 7).elementCount == 6)
      #expect(try wrap(owner, rows: 0, cols: 2).isEmpty)
    }
    #expect(flag.isReleased)
  }
}

@Suite(.checksKeptArguments) struct ErrorTests {
  @Test func openCVError() throws {
    let error = #expect(throws: OpenCVError.self) { try Mat().converted(.bgrToGray) }
    #expect(error?.code == Code.assertion)
    #expect(error?.name == "Assertion failed")
    #expect(error?.message.contains("!_src.empty()") == true)
    #expect(error?.function == "cvtColor")
    #expect(error.map { "\($0)" }?.hasPrefix("Assertion failed (-215) in cvtColor: ") == true)
  }

  @Test func otherExceptions() {
    func error(_ exception: lcvt_exception) -> OpenCVError? {
      #expect(throws: OpenCVError.self) { try check(lcvt_throw(exception)) }
    }
    #expect(error(LCVT_BAD_ALLOC)?.code == Code.noMemory)
    #expect(error(LCVT_BAD_ALLOC)?.name == "Insufficient memory")
    #expect(
      error(LCVT_RUNTIME_ERROR)
        == OpenCVError(code: 1, name: "C++ exception", message: "something else failed", function: ""))
    #expect(error(LCVT_INT)?.code == 1)
    #expect(
      error(LCVT_CV_ERROR) == OpenCVError(code: -212, name: "Parsing error", message: "bad file", function: "parse"))
    #expect(error(LCVT_CV_CODE_ZERO)?.code == -2)
  }

  /// More than any address space has. Sanitizers need `allocator_may_return_null=1`, see Scripts/test.sh.
  @Test func outOfMemory() {
    // The product is exactly `Int.max` bytes, the largest size LegoCV passes on to OpenCV.
    expectError(code: Code.noMemory, containing: "Failed to allocate") {
      _ = try Mat(shape: [7, 7, 73, 127, 337, 92737, 649657])
    }
  }

  @Test func stillWorksAfterErrors() throws {
    let m = try counting(rows: 4, cols: 4, channels: 3)
    for _ in 0..<100 { #expect(throws: OpenCVError.self) { try m.gaussianBlurred(kernel: (4, 4), sigmaX: 1) } }
    #expect(try m.converted(.bgrToGray).shape == [4, 4])
  }

  @Test func detailsBelongToTheThread() async {
    await withTaskGroup(of: Bool.self) { group in
      for i in 0..<200 {
        group.addTask {
          do throws(OpenCVError) {
            if i.isMultiple(of: 2) { _ = try Mat(rows: -i - 1, cols: 1) } else { _ = try Mat().converted(.bgrToGray) }
            return false
          } catch {
            return i.isMultiple(of: 2) ? error.message.contains("Size \(-i - 1) ") : error.function == "cvtColor"
          }
        }
      }
      for await isRight in group { #expect(isRight) }
    }
  }
}
