import LegoCV
import Testing

@Suite(.checksKeptArguments) struct ArithmeticTests {
  private func operands() throws -> (Mat, Mat, Scalar) {
    let source = try fixture("input/scene")
    return try (source.region(rows: 2..<5, cols: 3..<8), source.region(rows: 3..<6, cols: 8..<13), Scalar(2, 5, 11, 7))
  }

  @Test func matricesAndScalarsInEitherOrder() throws {
    let (a, b, s) = try operands()
    try expect(CV.add(a, b, dtype: .int16), matches: "core/addMatrices")
    try expect(CV.subtract(a, s, dtype: .int16), matches: "core/subtractScalar")
    try expect(CV.subtract(s, a, dtype: .int16), matches: "core/fromScalar")
    try expect(CV.multiply(a, b, scale: 0.25, dtype: .float32), matches: "core/product")
    try expect(CV.multiply(a, s, scale: 1.5, dtype: .float64), matches: "core/scaledProduct")
    try expect(CV.multiply(s, b), matches: "core/saturatedProduct")
    // Vectorized Float division may round the reciprocal before scaling.
    let rounding = Tolerance(maximum: 1e-6, share: 1)
    try expect(CV.divide(a, b, scale: 3.5, dtype: .float32), matches: "core/ratio", rounding)
    try expect(CV.divide(a, s, scale: 0.5, dtype: .float32), matches: "core/divisor", rounding)
    try expect(CV.divide(s, b, scale: 4, dtype: .float32), matches: "core/dividend", rounding)
    try expect(CV.divide(13, src2: b, dtype: .float32), matches: "core/reciprocal", rounding)
    try expect(CV.divide(13, src2: s), matches: "core/scalarReciprocal")
    try expect(CV.scaleAdd(a, alpha: 2, src2: b), matches: "core/scaleAdd")
    try expect(CV.addWeighted(a, alpha: -0.5, src2: b, beta: 1.25, gamma: 9, dtype: .float32), matches: "core/weighted")
    try expect(CV.convertScaleAbs(a, alpha: -3, beta: 47), matches: "core/absolute")
    #expect(throws: OpenCVError.self) { try CV.multiply(a, Mat(rows: 5, cols: 2)) }
  }

  @Test func lookupsDifferencesAndRanges() throws {
    let (a, b, s) = try operands()
    let table = (0..<256).flatMap { (i: Int) -> [UInt16] in
      [UInt16(i * 5), UInt16(i + 263), UInt16(1023 - i)]
    }
    let lut = try Mat(rows: 1, cols: 256, channels: 3, elements: table)
    try expect(CV.LUT(a, lut: lut), matches: "core/lookedUp")
    try expect(CV.absdiff(a, b), matches: "core/difference")
    try expect(CV.absdiff(a, s), matches: "core/rightDifference")
    try expect(CV.absdiff(s, b), matches: "core/leftDifference")
    try expect(CV.min(a, b), matches: "core/minimum")
    try expect(CV.max(a, b), matches: "core/maximum")
    try expect(CV.min(a, Scalar(12, 14, 17)), matches: "core/capped")
    try expect(CV.max(a, Scalar(18, 8, 11)), matches: "core/floor")
    try expect(CV.compare(a, b, cmpop: .lt), matches: "core/comparison")
    try expect(CV.inRange(a, lowerb: Scalar(10, 4, 8), upperb: Scalar(19, 16, 20)), matches: "core/scalarBounds")
    let middle = try fixture("input/scene").region(rows: 2..<5, cols: 5..<10)
    try expect(CV.inRange(middle, lowerb: a, upperb: b), matches: "core/arrayBounds")
    #expect(throws: OpenCVError.self) { try CV.LUT(a, lut: b) }
  }

  @Test func maskedBitsAndChannels() throws {
    let (a, b, _) = try operands()
    let mask = try Mat(rows: 3, cols: 5, elements: [UInt8(0), 0, 2, 1, 0, 0, 3, 0, 0, 1, 2, 3, 0, 4, 0])
    let bits = Scalar(5, 23, 11)
    try expect(CV.bitwise_and(a, bits, mask: mask), matches: "core/freshAnd")
    try expect(CV.bitwise_or(a, bits, mask: mask), matches: "core/freshOr")
    try expect(CV.bitwise_xor(a, bits, mask: mask), matches: "core/freshXor")
    let pixels: [UInt8] = Array(repeating: [57, 91, 77], count: 15).flatMap { $0 }
    var dst = try Mat(rows: 3, cols: 5, channels: 3, elements: pixels)
    try CV.bitwise_and(a, bits, mask: mask, into: &dst)
    try expect(dst, matches: "core/and")
    try CV.bitwise_or(a, bits, mask: mask, into: &dst)
    try expect(dst, matches: "core/or")
    try CV.bitwise_xor(a, bits, mask: mask, into: &dst)
    let saved = dst
    try CV.insertChannel(mask, dst: &dst, coi: 1)
    try expect(saved, matches: "core/xor")
    try expect(dst, matches: "core/inserted")
    try expect(CV.extractChannel(a, coi: 2), matches: "core/extracted")
    let nonzero = try CV.findNonZero(mask)
    #expect(try nonzero.flatMap { [Double($0.x), Double($0.y)] } == doubles(fixture("core/nonzero")))
    let m = try CV.mean(a, mask: mask), total = try CV.sum(a)
    let stats = try CV.meanStdDev(a, mask: mask)
    let counts = try [CV.hasNonZero(mask) ? 1.0 : 0, Double(CV.countNonZero(mask))]
    let values = [m.v0, m.v1, m.v2, m.v3, total.v0, total.v1, total.v2, total.v3]
    let scores = try [CV.norm(a, normType: .l1, mask: mask), CV.PSNR(a, b, R: 211)]
    // Standard deviation and PSNR use Double square roots and logarithms.
    try expectNumbers(counts + values + stats.mean + stats.stddev + scores, "math/masked", tolerance: 1e-12)
    #expect(throws: OpenCVError.self) { try CV.insertChannel(mask, dst: &dst, coi: 3) }
  }

  @Test func isolatedBorders() throws {
    let (a, _, _) = try operands()
    try expect(CV.copyMakeBorder(a, top: 2, bottom: 1, left: 3, right: 0, borderType: .reflect101),
               matches: "core/reflected")
    let indices = try [CV.borderInterpolate(-3, len: 7, borderType: .wrap),
                       CV.borderInterpolate(12, len: 5, borderType: .reflect101),
                       CV.borderInterpolate(14, len: 6, borderType: .constant)]
    try expectNumbers(indices.map(Double.init), "math/borders")
  }

  @Test func logarithmsPowersAndCoordinates() throws {
    let x = try Mat(rows: 2, cols: 3, elements: [0.25, 1.75, 2, 2.5, 3.25, 4.5])
    let y = try Mat(rows: 2, cols: 3, elements: [-1.25, 0.5, 0, 4, -2, 3])
    // Vector and scalar implementations differ in the last bits of Double math.
    let rounding = Tolerance(maximum: 2e-13, share: 1)
    try expect(CV.sqrt(x), matches: "core/sqrt", rounding)
    try expect(CV.pow(x, power: 1.5), matches: "core/pow", rounding)
    try expect(CV.exp(y), matches: "core/exp", rounding)
    try expect(CV.log(x), matches: "core/log", rounding)
    let polar = try CV.cartToPolar(x, y: y, angleInDegrees: true)
    try expect(polar.magnitude, matches: "core/radii", rounding)
    try expect(CV.magnitude(x, y: y), matches: "core/magnitude", rounding)
    // OpenCV approximates angles in Float, even with Double inputs. A few ulps at 360 degrees
    // are 0.00006 degrees. Converting that angle back to a vector scales the error by its length.
    try expect(polar.angle, matches: "core/degrees", Tolerance(maximum: 6e-5, share: 1))
    try expect(CV.phase(x, y: y), matches: "core/phase", Tolerance(maximum: 1e-6, share: 1))
    let xy = try CV.polarToCart(polar.magnitude, angle: polar.angle, angleInDegrees: true)
    try expect(xy.x, matches: "core/horizontal", Tolerance(maximum: 6e-6, share: 1))
    try expect(xy.y, matches: "core/vertical", Tolerance(maximum: 6e-6, share: 1))
    let range = try CV.checkRange(y, minVal: -1.5, maxVal: 4)
    try expectNumbers([range.result ? 1 : 0, Double(range.pos.x), Double(range.pos.y),
                       Double(CV.fastAtan2(-5, x: 3)), Double(CV.cubeRoot(-125))], "math/range", tolerance: 6e-5)
    #expect(throws: OpenCVError.self) { try CV.checkRange(y, quiet: false, minVal: -1.5, maxVal: 4) }
  }

  @Test func nonFiniteValues() throws {
    let values = try Mat(rows: 2, cols: 4, elements: [Float(1), .nan, 0, -.infinity, 2, .infinity, -7, .nan])
    try expect(CV.finiteMask(values), matches: "core/finite")
    var invalid = try Mat(rows: 2, cols: 3, elements: [Float(-5), .nan, 12, 0, 1, .nan])
    let original = invalid
    try CV.patchNaNs(&invalid, val: -13.25)
    try expect(invalid, matches: "core/patched")
    #expect(try original.element(at: [0, 1], as: Float.self).isNaN)
  }
}
