import LegoCV
import Testing

@Suite(.checksKeptArguments) struct FilterTests {
  private func gray() throws -> Mat { try fixture("imgproc/parent").region(rows: 1..<10, cols: 2..<15) }
  private func color() throws -> Mat { try fixture("input/scene").region(rows: 8..<17, cols: 9..<22) }

  @Test func kernelOrderAnchorsAndScale() throws {
    let source = try gray(), bgr = try color()
    let k = try CV.getDerivKernels(1, dy: 2, ksize: 5, normalize: true, ktype: .float64)
    try expect(k.kx, matches: "imgproc/kernelX")
    try expect(k.ky, matches: "imgproc/kernelY")
    // Gabor coefficients depend on exp, sin and cos in the platform's Double math library.
    let gabor = try CV.getGaborKernel(Size(width: 7, height: 5), sigma: 1.6, theta: 0.43, lambd: 3.1, gamma: 0.6)
    try expect(gabor, matches: "imgproc/gabor", Tolerance(maximum: 1e-14, share: 1))
    try expect(CV.sepFilter2D(bgr, ddepth: .float32, kernelX: k.kx, kernelY: k.ky, anchor: Point(x: 2, y: 1),
                              delta: -3.25, borderType: .replicate), matches: "imgproc/separable")
    let kernel = try Mat(rows: 2, cols: 3, elements: [Float(1), -2, 3, 0, 1, 2])
    let params = Filter2DParams(anchorX: 2, anchorY: 0, borderType: .reflect, ddepth: .float32, scale: 0.25, shift: -2.5)
    try expect(CV.filter2D(source, kernel: kernel, params: params), matches: "imgproc/parameterFilter")
    try expect(CV.boxFilter(bgr, ddepth: .float32, ksize: size(4, 3), anchor: Point(x: 1, y: 2),
                            normalize: false, borderType: .replicate), matches: "imgproc/box")
    // Squared UInt8 sums are divided by 15 in Double.
    try expect(CV.sqrBoxFilter(source, ddepth: .float64, ksize: size(3, 5), anchor: Point(x: 2, y: 1)),
               matches: "imgproc/squaredBox", Tolerance(maximum: 1e-11, share: 1))
    #expect(throws: OpenCVError.self) { try CV.getDerivKernels(0, dy: 0, ksize: 3) }
  }

  @Test func smoothingMorphologyAndPyramids() throws {
    let source = try gray(), bgr = try color()
    try expect(CV.blur(source, ksize: size(5, 3), anchor: Point(x: 1, y: 1), borderType: .reflect),
               matches: "imgproc/blur")
    try expect(CV.medianBlur(bgr, ksize: 3), matches: "imgproc/median")
    // The bilateral kernel normalizes Float weights before rounding to UInt8.
    try expect(CV.bilateralFilter(bgr, d: 5, sigmaColor: 19.5, sigmaSpace: 2.25, borderType: .replicate),
               matches: "imgproc/bilateral", .rounding)
    try expect(CV.stackBlur(bgr, ksize: size(5, 3)), matches: "imgproc/stack")
    let anchor = Point(x: 1, y: 2)
    let element = try CV.getStructuringElement(.cross, ksize: size(5, 3), anchor: anchor)
    try expect(CV.dilate(source, kernel: element, anchor: anchor, iterations: 2, borderValue: Scalar(31)),
               matches: "imgproc/dilated")
    let reduced = try CV.pyrDown(bgr, dstsize: size(7, 5), borderType: .reflect)
    try expect(reduced, matches: "imgproc/down")
    try expect(CV.pyrUp(reduced, dstsize: size(13, 9)), matches: "imgproc/up")
    try expect(CV.getRectSubPix(source, patchSize: size(5, 3), center: Point2f(x: 1.25, y: 4.75), patchType: .float32),
               matches: "imgproc/subpixel")
    #expect(throws: OpenCVError.self) { try CV.medianBlur(source, ksize: 4) }
    #expect(throws: OpenCVError.self) { try CV.pyrUp(reduced, dstsize: size(7, 5)) }
  }

  @Test func derivativesAndEdgeInputs() throws {
    let source = try gray()
    try expect(CV.Sobel(source, ddepth: .float32, dx: 2, dy: 1, ksize: 5, scale: 0.5, delta: -4.25,
                        borderType: .reflect), matches: "imgproc/sobel")
    try expect(CV.Scharr(source, ddepth: .int16, dx: 0, dy: 1, delta: 3, borderType: .replicate), matches: "imgproc/scharr")
    try expect(CV.Laplacian(source, ddepth: .float32, ksize: 3, scale: 0.25, delta: 1.5, borderType: .replicate),
               matches: "imgproc/laplacian")
    let gradients = try CV.spatialGradient(source, borderType: .replicate)
    try expect(gradients.dx, matches: "imgproc/gradientX")
    try expect(gradients.dy, matches: "imgproc/gradientY")
    try expect(CV.Canny(gradients.dx, dy: gradients.dy, threshold1: 70, threshold2: 220, l2gradient: true),
               matches: "imgproc/cannyGradients")
    #expect(throws: OpenCVError.self) { try CV.Canny(source, dy: gradients.dy, threshold1: 70, threshold2: 220) }
  }

  @Test func cornerResponsesAndDirections() throws {
    let source = try gray()
    // Float derivative products, sums and the eigenvector normalization round differently with FMA.
    let scores = Tolerance(maximum: 5e-7, share: 1)
    try expect(CV.cornerMinEigenVal(source, blockSize: 3, ksize: 5, borderType: .replicate),
               matches: "imgproc/minEigen", scores)
    try expect(CV.cornerHarris(source, blockSize: 4, ksize: 3, k: 0.075, borderType: .reflect),
               matches: "imgproc/harris", scores)
    // Normalizing a small direction vector amplifies the last few bits of its components.
    try expect(CV.cornerEigenValsAndVecs(source, blockSize: 3, ksize: 5, borderType: .replicate),
               matches: "imgproc/cornerEigen", Tolerance(maximum: 2e-5, share: 1))
    try expect(CV.preCornerDetect(source, ksize: 3, borderType: .reflect), matches: "imgproc/preCorner", scores)
    #expect(throws: OpenCVError.self) { try CV.cornerHarris(color(), blockSize: 4, ksize: 3, k: 0.075) }
  }

  @Test func contrastAtTwoDepthsAndCacheRelease() throws {
    try expect(CV.equalizeHist(gray()), matches: "imgproc/equalized")
    let wide = try fixture("imgproc/wide")
    let clahe = try CV.createCLAHE()
    try clahe.setTilesGridSize(size(3, 2))
    try clahe.setBitShift(4)
    try clahe.setClipLimit(2.75)
    let grid = try clahe.getTilesGridSize()
    try expectNumbers([Double(grid.width), Double(grid.height), Double(clahe.getBitShift()), clahe.getClipLimit()],
                      "filters/clahe")
    try expect(clahe.apply(wide), matches: "imgproc/clahe16")
    try clahe.collectGarbage()
    try expect(clahe.apply(wide), matches: "imgproc/clahe16Again")
    try expect(CV.medianBlur(wide, ksize: 5), matches: "imgproc/median16")
    #expect(throws: OpenCVError.self) { try CV.equalizeHist(wide) }
  }
}
