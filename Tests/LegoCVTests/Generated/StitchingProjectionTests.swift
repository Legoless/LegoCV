import Foundation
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
    #expect(throws: OpenCVError.self) { try CV.detail.resultRoi([], images: []) }
    #expect(throws: OpenCVError.self) { try CV.detail.resultRoi([], sizes: []) }
    #expect(throws: OpenCVError.self) { try CV.detail.resultRoiIntersection([], sizes: []) }
    #expect(throws: OpenCVError.self) { try CV.detail.resultTl([]) }
    // OpenCV returns the gap between images that don't overlap as if it were their intersection.
    let apart = [Point(), Point(x: 10, y: 0)], small = [Size](repeating: Size(width: 5, height: 5), count: 2)
    #expect(throws: OpenCVError.self) { try CV.detail.resultRoiIntersection(apart, sizes: small) }
    #expect(throws: OpenCVError.self) { try CV.detail.Timelapser.createDefault(.crop).initialize(apart, sizes: small) }
    #expect(try CV.detail.resultRoiIntersection([Point(), Point(x: 5, y: 1)], sizes: small)
            == Rect(x: 5, y: 1, width: 0, height: 4))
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
    // The automatic direction reads the third column of every rotation.
    for (rows, cols) in [(1, 3), (2, 2), (3, 2)] {
      var small = try [Mat](repeating: Mat(rows: rows, cols: cols, depth: .float32), count: 2)
      for kind in [CV.detail.WaveCorrectKind.auto, .horizontal] {
        expectError(code: Code.assertion, containing: "Size(3, 3)") { try CV.detail.waveCorrect(&small, kind: kind) }
      }
    }
    #expect(throws: OpenCVError.self) { try CV.detail.focalsFromHomography(rotations[0]) }
    #expect(throws: OpenCVError.self) { try CV.detail.calibrateRotatingCamera([]) }
  }

  @Test func focalEstimationIgnoresPaddingBetweenRows() throws {
    let matrix = try fixture("stitching/homography")
    let padded = try CV.copyMakeBorder(matrix, top: 0, bottom: 0, left: 1, right: 2, borderType: .replicate)
    let view = try padded.region(rows: 0..<3, cols: 1..<4)
    #expect(view.bytesPerRow > 3 * MemoryLayout<Double>.stride)
    let result = try CV.detail.focalsFromHomography(view)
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
    try expect(maps.xMap, matches: "stitching/xmap", floating)
    try expect(maps.yMap, matches: "stitching/ymap", floating)
    try expect(warped.dst, matches: "stitching/warped")
    try expect(back, matches: "stitching/back")
    expectError(code: Code.assertion, containing: "requires a type and scale") { _ = try PyRotationWarper() }
    #expect(throws: OpenCVError.self) { try PyRotationWarper(type: "unknown", scale: 1) }
    #expect(throws: OpenCVError.self) { try PyRotationWarper(type: "plane", scale: 0) }
    #expect(throws: OpenCVError.self) { try CV.detail.SphericalProjector(scale: 1, K: image, R: r) }
    #expect(throws: OpenCVError.self) { try warper.warpPoint(p, K: k, R: image) }
  }

  /// A camera that looks along the singularity of a projection puts an edge of the result at infinity.
  @Test func projectionsWithoutBounds() throws {
    let size = Size(width: 32, height: 24)
    let image = try Mat(rows: size.height, cols: size.width, channels: 3)
    let k = try Mat(rows: 3, cols: 3, elements: [30, 0, 16, 0, 30, 12, 0, 0, 1] as [Float])
    let none = try Mat(rows: 3, cols: 3, depth: .float32)
    func turn(_ degrees: Float) throws -> Mat {
      let c = cos(degrees * .pi / 180), s = sin(degrees * .pi / 180)
      return try Mat(rows: 3, cols: 3, elements: [c, 0, s, 0, 1, 0, -s, 0, c])
    }
    func reject(_ type: String, _ size: Size, _ k: Mat, _ r: Mat) throws {
      let warper = try PyRotationWarper(type: type, scale: 30)
      expectError(code: Code.assertion, containing: "projects") { _ = try warper.buildMaps(size, K: k, R: r) }
      expectError(code: Code.assertion, containing: "projects") { _ = try warper.warpRoi(size, K: k, R: r) }
      guard size.width == image.cols else { return }
      expectError(code: Code.assertion, containing: "projects") {
        _ = try warper.warp(image, K: k, R: r, interpMode: .linear, borderMode: .constant)
      }
    }
    for type in ["spherical", "cylindrical", "plane", "transverseMercator"] {
      try reject(type, Size(), k, turn(0))
      try reject(type, Size(width: -3, height: 4), k, turn(0))
      try reject(type, size, none, turn(0))
      try reject(type, size, k, none)
    }
    // cos(.pi / 2) is only approximately zero. A nearly vertical projection can still have
    // representable bounds and ask for hundreds of millions of rows. Check only the bounds here.
    let quarterTurn = try Mat(rows: 3, cols: 3, elements: [0, 0, 1, 0, 1, 0, -1, 0, 0] as [Float])
    for type in ["compressedPlaneA2B1", "compressedPlaneA1.5B1", "affine"] {
      let warper = try PyRotationWarper(type: type, scale: 1024)
      expectError(code: Code.assertion, containing: "projects") { _ = try warper.warpRoi(size, K: k, R: quarterTurn) }
    }

    for type in ["plane", "affine", "spherical", "cylindrical", "fisheye", "stereographic", "mercator", "transverseMercator",
                 "compressedPlaneA2B1", "compressedPlanePortraitA1.5B1", "paniniA2B1", "paniniPortraitA1.5B1"] {
      let warper = try PyRotationWarper(type: type, scale: 30)
      for degrees: Float in [0, 20, -35] {
        let maps = try warper.buildMaps(size, K: k, R: turn(degrees))
        #expect(maps.xMap.rows == maps.result.height + 1 && maps.yMap.cols == maps.result.width + 1)
      }
    }
  }

  /// cv::remap reads outside of the image for other borders, and takes a flag that makes its maps relative.
  @Test func warpersCheckTheBorderAndInterpolation() throws {
    let image = try fixture("Generated/patch")
    let k = try fixture("stitching/K"), r = try fixture("stitching/R")
    let warper = try PyRotationWarper(type: "plane", scale: 7)
    let size = Size(width: image.cols, height: image.rows)
    let warped = try warper.warp(image, K: k, R: r, interpMode: .linear, borderMode: .constant).dst
    let relative = InterpolationFlags(rawValue: 32 | InterpolationFlags.linear.rawValue)
    for (mode, border) in [(.cubic, .isolated), (.linear, BorderTypes(rawValue: 9)), (relative, .constant)]
        as [(InterpolationFlags, BorderTypes)] {
      expectError(code: Code.assertion, containing: "border_mode") {
        _ = try warper.warp(image, K: k, R: r, interpMode: mode, borderMode: border)
      }
      expectError(code: Code.assertion, containing: "border_mode") {
        _ = try warper.warpBackward(warped, K: k, R: r, interpMode: mode, borderMode: border, dstSize: size)
      }
    }
    expectError(code: Code.assertion, containing: "dst_size") {
      _ = try warper.warpBackward(Mat(rows: 2, cols: 2), K: k, R: r, interpMode: .linear, borderMode: .constant,
                                  dstSize: Size(width: -3, height: -3))
    }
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
