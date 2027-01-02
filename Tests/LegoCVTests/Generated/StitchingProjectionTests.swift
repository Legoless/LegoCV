import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct StitchingProjectionTests {
  @Test func signedCornersSizesAndImageBounds() throws {
    let corners = [Point(x: -3, y: 5), Point(x: 2, y: -2)]
    let sizes = [Size(width: 10, height: 8), Size(width: 7, height: 11)]
    let images = try sizes.map { try Mat(rows: $0.height, cols: $0.width) }
    let overlap = try CV.detail.overlapRoi(corners[0], corners[1], sz1: sizes[0], sz2: sizes[1])
    let outer = try CV.detail.resultRoi(corners, images: images)
    #expect(try outer == CV.detail.resultRoi(corners, sizes: sizes))
    let inner = try CV.detail.resultRoiIntersection(corners, sizes: sizes)
    let top = try CV.detail.resultTl(corners)
    var values = try [overlap.result ? 1 : 0, top.x, top.y, CV.detail.stitchingLogLevel()]
    for rect in [overlap.roi, outer, inner] { values += [rect.x, rect.y, rect.width, rect.height] }
    try CV.setRNGSeed(917)
    values += try CV.detail.selectRandomSubset(4, size: 17)
    try expectNumbers(values.map(Double.init), "stitching/regions")
    #expect(throws: OpenCVError.self) { try CV.detail.resultRoi(corners, images: [images[0]]) }
  }

  @Test func cameraIntrinsicsAndRotationCorrection() throws {
    let camera = CV.detail.CameraParams(focal: 24, aspect: 1.25, ppx: 9, ppy: 7, R: Mat(), t: Mat())
    try expect(camera.K(), matches: "stitching/intrinsic")
    let transforms = try (0..<3).map { try fixture("stitching/transform\($0)") }
    let calibrated = try CV.detail.calibrateRotatingCamera(transforms)
    try #require(calibrated.result)
    // Double-precision SVD, Cholesky and focal-length formulas round at the last few bits.
    try expect(calibrated.K, matches: "stitching/calibrated", Tolerance(maximum: 1e-12, share: 1))
    let focals = try CV.detail.focalsFromHomography(fixture("stitching/homography"))
    try expectNumbers([focals.f0, focals.f1, focals.f0Ok ? 1 : 0, focals.f1Ok ? 1 : 0],
                      "stitching/focals", tolerance: 1e-12)
    var rotations = try (0..<3).map { try fixture("stitching/roll\($0)") }
    let prior = rotations
    try CV.detail.waveCorrect(&rotations, kind: .horizontal)
    try #require(rotations.count == prior.count)
    for i in rotations.indices {
      try expect(prior[i], matches: "stitching/roll\(i)")
      // Wave correction normalizes Float eigenvectors.
      try expect(rotations[i], matches: "stitching/wave\(i)", Tolerance(maximum: 2e-7, share: 1))
    }
    #expect(throws: OpenCVError.self) { try CV.detail.focalsFromHomography(rotations[0]) }
    #expect(throws: OpenCVError.self) { try CV.detail.calibrateRotatingCamera([]) }
  }

  @Test func focalEstimationIgnoresPaddingBetweenRows() throws {
    let matrix = try fixture("stitching/homography")
    let padded = try CV.copyMakeBorder(matrix, top: 0, bottom: 0, left: 1, right: 2, borderType: .replicate)
    let view = try padded.region(rows: 0..<3, cols: 1..<4)
    #expect(view.bytesPerRow > 3 * MemoryLayout<Double>.stride)
    // Only the binding should pack the homography. The retention check also makes a packed copy.
    let result = try Mat.$keptArgumentHandler.withValue(nil) { try CV.detail.focalsFromHomography(view) }
    // The two estimates divide and take square roots in double precision.
    try expectNumbers([result.f0, result.f1, result.f0Ok ? 1 : 0, result.f1Ok ? 1 : 0],
                      "stitching/focals", tolerance: 1e-12)
  }

  @Test func projectorsAndRotationMaps() throws {
    let k = try fixture("stitching/K"), r = try fixture("stitching/R")
    let p = Point2f(x: 2.5, y: 4.25)
    let spherical = try CV.detail.SphericalProjector(scale: 9.5, K: k, R: r)
    let mapped = try spherical.mapForward(p.x, y: p.y)
    let original = try spherical.mapBackward(mapped.u, v: mapped.v)
    let warper = try PyRotationWarper(type: "plane", scale: 9.5)
    let before = try warper.getScale()
    try warper.setScale(11)
    let point = try warper.warpPoint(p, K: k, R: r)
    let inverse = try warper.warpPointBackward(point, K: k, R: r)
    let values = try [mapped.u, mapped.v, original.x, original.y, before, warper.getScale(),
                      point.x, point.y, inverse.x, inverse.y]
    // Float trigonometry and matrix multiplication can differ by one ulp in the projection.
    try expectNumbers(values.map(Double.init), "stitching/points", tolerance: 1e-6)

    let image = try fixture("Generated/patch")
    let size = Size(width: image.cols, height: image.rows)
    let maps = try warper.buildMaps(size, K: k, R: r)
    let roi = try warper.warpRoi(size, K: k, R: r)
    let warped = try warper.warp(image, K: k, R: r, interpMode: .linear, borderMode: .replicate)
    let back = try warper.warpBackward(warped.dst, K: k, R: r, interpMode: .nearest,
                                      borderMode: .reflect, dstSize: size)
    let bounds = [maps.result.x, maps.result.y, maps.result.width, maps.result.height,
                  roi.x, roi.y, roi.width, roi.height, warped.result.x, warped.result.y]
    try expectNumbers(bounds.map(Double.init), "stitching/warpBounds")
    // Each map stores the Float projection of every destination point.
    let floating = Tolerance(maximum: 1e-6, share: 1)
    try expect(maps.xmap, matches: "stitching/xmap", floating)
    try expect(maps.ymap, matches: "stitching/ymap", floating)
    try expect(warped.dst, matches: "stitching/warped")
    try expect(back, matches: "stitching/back")
    expectError(code: Code.assertion, containing: "requires a type and scale") { _ = try PyRotationWarper() }
    #expect(throws: OpenCVError.self) { try PyRotationWarper(type: "unknown", scale: 1) }
    #expect(throws: OpenCVError.self) { try PyRotationWarper(type: "plane", scale: 0) }
    #expect(throws: OpenCVError.self) { try CV.detail.SphericalProjector(scale: 1, K: image, R: r) }
    #expect(throws: OpenCVError.self) { try warper.warpPoint(p, K: k, R: image) }
  }

  @Test func transparentBordersKeepTheCallersPixels() throws {
    let image = try fixture("Generated/patch")
    let k = try fixture("stitching/K"), r = try fixture("stitching/R")
    let warper = try PyRotationWarper(type: "plane", scale: 7)
    let former = try fixture("stitching/forwardBase")
    let other = try fixture("stitching/backwardBase")
    var forward = former, backward = other
    let corner = try warper.warp(image, K: k, R: r, interpMode: .nearest, borderMode: .transparent, into: &forward)
    try expectNumbers([Double(corner.x), Double(corner.y)], "stitching/transparentCorner")
    try expect(forward, matches: "stitching/transparentForward")
    try warper.warpBackward(forward, K: k, R: r, interpMode: .nearest, borderMode: .transparent,
                            dstSize: Size(width: image.cols, height: image.rows), into: &backward)
    try expect(backward, matches: "stitching/transparentBackward")
    try expect(former, matches: "stitching/forwardBase")
    try expect(other, matches: "stitching/backwardBase")
  }
}
