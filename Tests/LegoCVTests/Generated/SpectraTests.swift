import LegoCV
import Testing

@Suite(.checksKeptArguments) struct SpectraTests {
  @Test func partialRowsConjugationAndInverseScaling() throws {
    let source = try fixture("core/signal"), divisor = try fixture("core/divisorSpectrum")
    // The Double FFT butterfly and cosine stages can round differently across CPUs.
    let rounding = Tolerance(maximum: 1e-12, share: 1)
    let rows = try CV.dft(source, flags: [.rows, .complexOutput], nonzeroRows: 2)
    try expect(rows, matches: "core/fourierRows", rounding)
    var reused = try Mat(rows: 4, cols: 6, channels: 2, elements: [Double](repeating: 19, count: 48))
    try CV.dft(source, flags: [.rows, .complexOutput], nonzeroRows: 2, into: &reused)
    try expect(reused, matches: "core/fourierRows", rounding)
    try expect(CV.idft(rows, flags: [.rows, .scale, .realOutput], nonzeroRows: 2),
               matches: "core/inverseRows", rounding)
    try expect(CV.mulSpectrums(rows, b: divisor, flags: .rows, conjB: true), matches: "core/spectrumProduct", rounding)
    try expect(CV.divSpectrums(rows, b: divisor, flags: .rows), matches: "core/spectrumRatio", rounding)
    let cosine = try CV.dct(source)
    try expect(cosine, matches: "core/cosine", rounding)
    try expect(CV.idct(cosine), matches: "core/inverseCosine", rounding)
    try expectNumbers([Double(CV.getOptimalDFTSize(67)), Double(CV.getOptimalDFTSize(127))], "math/optimalSize")
    #expect(throws: OpenCVError.self) { try CV.dft(source, flags: .complexInput) }
    #expect(throws: OpenCVError.self) { try CV.mulSpectrums(rows, b: source, flags: []) }
  }

  @Test func seededNoiseAndPixelShuffle() throws {
    var bytes = try Mat(rows: 3, cols: 5, channels: 3)
    var values = try Mat(rows: 2, cols: 7, depth: .float32, channels: 2)
    // OpenCV keeps the generator on the current thread. No suspension between seeding and use.
    try CV.setRNGSeed(345)
    try CV.randu(&bytes, low: Scalar(1, 23, 90), high: Scalar(17, 47, 134))
    try expect(bytes, matches: "core/uniformBytes")
    let low = try Mat(rows: 1, cols: 2, elements: [-2.5, 5.25])
    let high = try Mat(rows: 1, cols: 2, elements: [2.75, 12.75])
    // Scaling the random samples and applying the matrix use Float products and sums.
    let rounding = Tolerance(maximum: 2e-6, share: 1)
    try CV.setRNGSeed(-191)
    try CV.randu(&values, low: low, high: high)
    try expect(values, matches: "core/uniformValues", rounding)
    try CV.setRNGSeed(921)
    try CV.randn(&values, mean: Scalar(0.75, 12), stddev: Scalar(1.25, 3.5))
    try expect(values, matches: "core/normal", rounding)
    let matrix = try Mat(rows: 2, cols: 2, elements: [3.0, 0.25, -0.5, 2])
    try CV.setRNGSeed(1893)
    try CV.randn(&values, mean: low, stddev: matrix)
    try expect(values, matches: "core/normalMatrix", rounding)
    let original = bytes
    try CV.setRNGSeed(729)
    try CV.randShuffle(&bytes, iterFactor: 2.25)
    try CV.setRNGSeed(0)
    try expect(bytes, matches: "core/shuffled")
    try expect(original, matches: "core/uniformBytes")
  }
}
