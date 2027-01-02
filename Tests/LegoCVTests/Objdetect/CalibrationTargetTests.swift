import LegoCV
import Testing

@Suite(.checksKeptArguments) struct CalibrationTargetTests {
  @Test func chessboardMetadataRefinementAndSharpness() throws {
    let image = try fixture("targets/chess"), size = Size(width: 6, height: 5)
    try CV.setRNGSeed(104)
    let possible = try CV.checkChessboard(image, size: size)
    let classic = try CV.findChessboardCorners(image, patternSize: size)
    // Float subpixel fits differ slightly across vectorized gradient kernels.
    let fit = Tolerance(maximum: 1e-4, share: 1)
    try expect(classic.corners, matches: "targets/corners", fit)
    var marked = try CV.cvtColor(image, code: .gray2bgr)
    try CV.drawChessboardCorners(&marked, patternSize: size, corners: classic.corners, patternWasFound: classic.result)
    try expect(marked, matches: "targets/drawing")
    var points = classic.corners
    let refined = try CV.find4QuadCornerSubpix(image, corners: &points, regionSize: Size(width: 4, height: 5))
    try expect(points, matches: "targets/subpixel")
    try expect(classic.corners, matches: "targets/corners", fit)
    let sectors = try CV.findChessboardCornersSB(image, patternSize: size)
    try expect(sectors.corners, matches: "targets/sectors", fit)
    let all = try CV.findChessboardCornersSBWithMeta(image, patternSize: size, flags: .exhaustive)
    try expect(all.corners, matches: "targets/exhaustive", fit)
    try expect(all.meta, matches: "targets/meta")
    let sharp = try CV.estimateChessboardSharpness(image, patternSize: size, corners: all.corners,
                                                  riseDistance: 0.75, vertical: true)
    // Edge positions are interpolated between the fitted corners.
    try expect(sharp.sharpness, matches: "targets/edges", fit)
    let s = sharp.result
    try expectNumbers([s.v0, s.v1, s.v2, s.v3], "targets/sharpness", tolerance: 1e-6)
    try expectNumbers([possible, classic.result, refined, sectors.result, all.result].map { $0 ? 1 : 0 }, "targets/found")
    let markedOnly = try CV.findChessboardCornersSBWithMeta(image, patternSize: size, flags: .marker)
    try expectNumbers([markedOnly.result, markedOnly.corners.isEmpty, markedOnly.meta.isEmpty].map { $0 ? 1 : 0 },
                      "targets/markerRequired")
    #expect(throws: OpenCVError.self) {
      try CV.estimateChessboardSharpness(image, patternSize: Size(width: 4, height: 4), corners: points)
    }
  }

  @Test func symmetricAndStaggeredCircleCenters() throws {
    let grid = try CV.findCirclesGrid(fixture("targets/grid"), patternSize: Size(width: 5, height: 4))
    try #require(grid.result)
    try expect(grid.centers, matches: "targets/centers")
    var p = try CirclesGridFinderParameters()
    let sizes = [Double(p.densityNeighborhoodSize.width), Double(p.densityNeighborhoodSize.height), Double(p.minDensity),
                 Double(p.kmeansAttempts), Double(p.minDistanceToAddKeypoint), Double(p.keypointScale)]
    let gains = [p.minGraphConfidence, p.vertexGain, p.vertexPenalty, p.existingVertexGain,
                 p.edgeGain, p.edgePenalty, p.convexHullFactor, p.minRNGEdgeSwitchDist].map(Double.init)
    let values = sizes + gains + [Double(p.gridType.rawValue), Double(p.squareSize), Double(p.maxRectifiedDistance)]
    try expectNumbers(values, "targets/parameters")
    p.squareSize = 1.5
    p.maxRectifiedDistance = 0.625
    p.gridType = .asymmetricGrid
    let flags: CirclesGridFlags = [.asymmetricGrid, .clustering]
    let staggered = try CV.findCirclesGrid(fixture("targets/staggered"), patternSize: Size(width: 4, height: 7),
                                           flags: flags, blobDetector: SimpleBlobDetector.create(), parameters: p)
    try #require(staggered.result)
    try expect(staggered.centers, matches: "targets/alternateCenters")
    let raw = try fixture("Generated/targets/flags").elements(as: Double.self).map(Int.init)
    try #require(raw.count == 3)
    #expect(ChessboardFlags(rawValue: raw[0]) == [.adaptiveThresh, .normalizeImage])
    #expect(CirclesGridFlags(rawValue: raw[1]) == flags)
    #expect(CirclesGridFinderParameters.GridType(rawValue: raw[2]) == p.gridType)
  }
}
