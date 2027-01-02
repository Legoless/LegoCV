import Foundation
import Testing
@testable import LegoCV

extension PreconditionTests {
  @Test func enclosingPolygonNeedsAUsableChainOfSides() throws {
    let square = try Mat(rows: 4, cols: 1, channels: 2, elements: [Float(0), 0, 10, 0, 10, 10, 0, 10])
    for k in [2, 3, 5] { rejected { _ = try CV.minEnclosingConvexPolygon(square, k: k) } }
    let triangle = try square.region(rows: 0..<3, cols: 0..<1)
    #expect(try CV.minEnclosingConvexPolygon(triangle, k: 3).result == 50)
    #expect(try CV.minEnclosingConvexPolygon(square, k: 4).result == 100)
    var invalid = square
    try invalid.setElement(Float.nan, at: [0, 0])
    rejected { _ = try CV.minEnclosingConvexPolygon(invalid, k: 4) }
    for k in [8, 14] {
      let ring = (0...k).flatMap { i -> [Float] in
        let a = 2 * Float.pi * Float(i) / Float(k + 1)
        return [100 + 40 * cos(a), 100 + 60 * sin(a)]
      }
      let points = try Mat(rows: k + 1, cols: 1, channels: 2, elements: ring)
      rejected { _ = try CV.minEnclosingConvexPolygon(points, k: k) }
      #expect(try CV.minEnclosingConvexPolygon(points, k: k + 1).result > 0)
    }
  }

  @Test func spanningTreesRejectNegativeEndpoints() throws {
    for algorithm in [MSTAlgorithm.prim, .kruskal] {
      for edge in [MSTEdge(source: -1, target: 0, weight: 1), MSTEdge(source: 1, target: -1, weight: 1)] {
        rejected { _ = try CV.buildMST(2, inputEdges: [edge], algorithm: algorithm) }
      }
      let edge = MSTEdge(source: 0, target: 1, weight: 1)
      let tree = try CV.buildMST(2, inputEdges: [edge], algorithm: algorithm)
      #expect(tree.result && tree.resultingEdges == [edge])
    }
  }

  @Test func usacSamplingAndDistortion() throws {
    let points = try fixture("Generated/poseWorld")
    let a = try fixture("Generated/poseImage"), b = try fixture("Generated/poseSecondImage")
    var camera = try fixture("Generated/poseCamera")
    let distortion = try fixture("Generated/poseDistortion")
    var params = try UsacParams()
    params.isParallel = true
    params.sampler = .prosac
    rejected { _ = try CV.findHomography(a, dstPoints: a, params: params) }
    rejected { _ = try CV.estimateAffine2D(a, a, params: params) }
    rejected { _ = try CV.findFundamentalMat(a, b, params: params) }
    rejected { _ = try CV.solvePnPRansac(points, imagePoints: a, cameraMatrix: &camera, distCoeffs: distortion, params: params) }
    func essential(_ params: UsacParams, _ first: Mat, _ second: Mat) throws -> Mat {
      try CV.findEssentialMat(a, b, cameraMatrix1: camera, cameraMatrix2: camera, distCoeff1: first,
                              distCoeff2: second, params: params).result
    }
    rejected { _ = try essential(params, Mat(), Mat()) }
    params.isParallel = false
    let homography = try CV.findHomography(a, dstPoints: a, params: params).result
    let affine = try CV.estimateAffine2D(a, a, params: params).result
    let fundamental = try CV.findFundamentalMat(a, b, params: params).result
    #expect([homography, affine, fundamental].allSatisfy { $0.cols == 3 })
    let solved = try CV.solvePnPRansac(points, imagePoints: a, cameraMatrix: &camera, distCoeffs: distortion, params: params)
    var sizes = [homography.rows, affine.rows, fundamental.rows, solved.result ? 1 : 0]
    sizes.append(try essential(params, distortion, distortion).rows)
    for sampler in [SamplingMethod.napsac, .progressiveNapsac] {
      params.sampler = sampler
      rejected { _ = try essential(params, distortion, Mat()) }
      rejected { _ = try essential(params, Mat(), distortion) }
      sizes.append(try essential(params, Mat(), Mat()).rows)
    }
    params.sampler = .uniform
    params.loMethod = .graphCut
    rejected { _ = try essential(params, distortion, distortion) }
    sizes.append(try essential(params, Mat(), Mat()).rows)
    try expectNumbers(sizes.map(Double.init), "usacModels")
  }

  @Test func rectificationRequiresCameraAndFundamentalMatrices() throws {
    let k = try fixture("Generated/poseCamera")
    let size = Size(width: 160, height: 120)
    let r = try Mat(rows: 3, cols: 3, elements: [Double(1), 0, 0, 0, 1, 0, 0, 0, 1])
    let t = try Mat(rows: 3, cols: 1, elements: [Double(-1), 0, 0])
    func rectify(_ first: Mat, _ second: Mat) throws -> Mat {
      try CV.stereoRectify(first, distCoeffs1: Mat(), cameraMatrix2: second, distCoeffs2: Mat(),
                           imageSize: size, R: r, T: t).Q
    }
    rejected { _ = try rectify(Mat(), k) }
    rejected { _ = try rectify(k, t) }
    rejected { _ = try rectify(k, Mat()) }
    #expect(try rectify(k, k).shape == [4, 4])
    let points = try fixture("Generated/poseImage")
    for invalid in [Mat(), t] {
      rejected { _ = try CV.stereoRectifyUncalibrated(points, points, F: invalid, imgSize: size) }
    }
    let fundamental = try Mat(rows: 3, cols: 3, elements: [Double(0), 0, 0, 0, 0, 1, 0, -1, 0])
    let rectified = try CV.stereoRectifyUncalibrated(points, points, F: fundamental, imgSize: size)
    #expect(rectified.result && rectified.H1.shape == [3, 3] && rectified.H2.shape == [3, 3])
  }

  @Test func usacReadsARegionOfALargerCameraMatrix() throws {
    let a = try fixture("Generated/geometry/left"), b = try fixture("Generated/geometry/right")
    let k = try fixture("Generated/geometry/K1")
    func fit(_ camera: Mat, _ method: RobustEstimationMethod) throws -> Mat {
      try CV.findEssentialMat(a, b, cameraMatrix: camera, method: method).result
    }
    let packed = try fit(k, .usacDefault)
    try #require(packed.shape == [3, 3])
    #expect(try fit(paddedCameraRows(k), .usacDefault).elements(as: Double.self) == packed.elements())
    let corner = try k.region(rows: 0..<1, cols: 0..<1)
    let wide = try Mat(rows: 3, cols: 3, depth: .float64, channels: 2)
    for camera in [corner, wide] {
      for method in [RobustEstimationMethod.usacDefault, .ransac] { rejected { _ = try fit(camera, method) } }
    }
    #expect(try fit(k, .ransac).cols == 3)

    func pair(_ first: Mat, _ second: Mat) throws -> Mat {
      try CV.findEssentialMat(a, b, cameraMatrix1: first, cameraMatrix2: second, distCoeff1: Mat(), distCoeff2: Mat(),
                              params: UsacParams()).result
    }
    let both = try pair(k, k)
    #expect(both.shape == [3, 3])
    #expect(try pair(paddedCameraRows(k), paddedCameraRows(k)).elements(as: Double.self) == both.elements())
    for camera in [corner, wide] {
      rejected { _ = try pair(camera, k) }
      rejected { _ = try pair(k, camera) }
    }
  }

  @Test func triangulationNeedsTwoCoordinatesPerPoint() throws {
    let first = try Mat(rows: 3, cols: 4, elements: [1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0])
    let second = try Mat(rows: 3, cols: 4, elements: [1.0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 1, 0])
    func solve(_ a: Mat, _ b: Mat) throws -> Mat { try CV.triangulatePoints(first, second, projPoints1: a, projPoints2: b) }
    let a = try Mat(rows: 2, cols: 3, elements: [0.5, 0.25, 0, 0.1, 0.2, 0.3])
    let b = try Mat(rows: 2, cols: 3, elements: [0.25, 0, -0.25, 0.1, 0.2, 0.3])
    for invalid in try [a.region(rows: 0..<1, cols: 0..<3), Mat(rows: 3, cols: 3, depth: .float64),
                        Mat(rows: 2, cols: 3, depth: .float64, channels: 2)] {
      rejected { _ = try solve(invalid, b) }
      rejected { _ = try solve(a, invalid) }
    }
    let planar = try solve(a, b)
    #expect(planar.shape == [4, 3])
    // The same points with two channels, in a row, in a column and with one point only.
    let pairs = try [a, b].map { try CV.transpose($0).copy().reshaped(to: [3, 1], channels: 2) }
    #expect(try solve(pairs[0], pairs[1]).elements(as: Double.self) == planar.elements())
    let row = try solve(pairs[0].reshaped(to: [1, 3]), pairs[1].reshaped(to: [1, 3]))
    #expect(try row.elements(as: Double.self) == planar.elements())
    let single = try pairs.map { try $0.region(rows: 0..<1, cols: 0..<1) }
    #expect(try solve(single[0], single[1]).shape == [4, 1])
    #expect(try solve(a.region(rows: 0..<2, cols: 0..<1), b.region(rows: 0..<2, cols: 0..<1)).shape == [4, 1])
  }

  @Test func visiblePointsComeInPairs() throws {
    let identity = try Mat(rows: 3, cols: 3, elements: [1.0, 0, 0, 0, 1, 0, 0, 0, 1])
    let normal = try Mat(rows: 3, cols: 1, elements: [0.0, 0, 1])
    let points = try Mat(rows: 4, cols: 1, channels: 2, elements: [Float(0), 0, 1, 0, 1, 1, 0, 1])
    func filter(_ before: Mat, _ after: Mat) throws -> Mat {
      try CV.filterHomographyDecompByVisibleRefpoints([identity], normals: [normal], beforePoints: before, afterPoints: after)
    }
    let fewer = try points.region(rows: 0..<3, cols: 0..<1)
    rejected { _ = try filter(points, fewer) }
    rejected { _ = try filter(fewer, points) }
    #expect(try filter(points, points.reshaped(to: [1, 4])).elements() == [0] as [Int32])
  }

  @Test func curvesMustBeFinite() throws {
    let curve = try Mat(rows: 5, cols: 1, channels: 2, elements: [Float(0), 0, 5, 0.1, 10, 0, 10, 10, 0, 10])
    for value in [Float.nan, .infinity] {
      for index in 0..<5 {
        var invalid = curve
        try invalid.setElement(value, at: [index, 0])
        rejected { _ = try CV.approxPolyDP(invalid, epsilon: 1, closed: true) }
        rejected { _ = try CV.approxPolyDP(invalid, epsilon: 1, closed: false) }
      }
    }
    #expect(try CV.approxPolyDP(curve, epsilon: 1, closed: true).rows == 4)
    let whole = try Mat(rows: 3, cols: 1, channels: 2, elements: [Int32(0), 0, 5, 0, 10, 0])
    #expect(try CV.approxPolyDP(whole, epsilon: 1, closed: false).rows == 2)
  }
}
