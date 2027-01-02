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
}
