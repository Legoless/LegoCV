import Testing
@testable import LegoCV

extension PreconditionTests {
  @Test func threePointsAndAnInitialPose() throws {
    let k = try fixture("Generated/poseCamera"), d = try fixture("Generated/poseDistortion")
    let world = try fixture("Generated/poseWorld").region(rows: 0..<3, cols: 0..<1)
    let image = try fixture("Generated/poseImage").region(rows: 0..<3, cols: 0..<1)
    let fish = try fixture("Generated/poseFishImage").region(rows: 0..<3, cols: 0..<1)
    let seedR = try fixture("Generated/poseGuessR"), seedT = try fixture("Generated/poseGuessT")
    var r = seedR, t = seedT
    rejected { _ = try CV.solvePnP(world, imagePoints: image, cameraMatrix: k, distCoeffs: d) }
    let solved = try CV.solvePnP(world, imagePoints: image, cameraMatrix: k, distCoeffs: d, rvec: &r, tvec: &t)
    #expect(solved)
    // Iterative undistortion and the final linear solve use different math libraries on Linux.
    let tolerance = Tolerance(maximum: 2e-7, share: 1)
    try expect(r, matches: "Generated/poseMinimalR", tolerance)
    try expect(t, matches: "Generated/poseMinimalT", tolerance)
    r = seedR
    t = seedT
    let wide = try CV.fisheye.solvePnP(world, imagePoints: fish, cameraMatrix: k, distCoeffs: d, rvec: &r, tvec: &t)
    #expect(wide)
    try expect(r, matches: "Generated/poseFishMinimalR", tolerance)
    try expect(t, matches: "Generated/poseFishMinimalT", tolerance)

    let result = try CV.solvePnPGeneric(world, imagePoints: image, cameraMatrix: k, distCoeffs: d,
                                        useExtrinsicGuess: true, rvec: seedR, tvec: seedT)
    #expect(result.result == 1)
    try expect(seedR, matches: "Generated/poseGuessR")
    try expect(seedT, matches: "Generated/poseGuessT")
  }

  @Test func ransacUsesInputVectorsAndEmptiesUndefinedOutputs() throws {
    let k = try fixture("Generated/poseCamera"), d = try fixture("Generated/poseDistortion")
    let world = try fixture("Generated/poseWorld")
    let image = try fixture("Generated/poseImage"), fish = try fixture("Generated/poseFishImage")
    let row = try Mat(rows: 1, cols: 3, elements: [Float(0.2), -0.11, 0.04])
    let padded = try Mat(rows: 3, cols: 2, elements: [0.23, 1, -0.12, 1, 5, 1] as [Double])
    let column = try padded.region(rows: 0..<3, cols: 0..<1)
    var r = Mat(), t = column
    rejected { _ = try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: k, distCoeffs: d, rvec: &r, tvec: &t) }
    r = row
    t = try Mat(rows: 3, cols: 1)
    rejected { _ = try CV.fisheye.solvePnPRansac(world, imagePoints: fish, cameraMatrix: k, distCoeffs: d,
                                                 rvec: &r, tvec: &t) }
    r = row
    t = column
    let pin = try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: k, distCoeffs: d, rvec: &r, tvec: &t)
    #expect(pin.result && pin.inliers.elementCount == world.rows)
    // RANSAC samples single-precision coordinates before the double-precision refinement.
    let tolerance = Tolerance(maximum: 2e-6, share: 1)
    try expect(r, matches: "Generated/poseRobustR", tolerance)
    try expect(t, matches: "Generated/poseRobustT", tolerance)
    r = row
    t = column
    let wide = try CV.fisheye.solvePnPRansac(world, imagePoints: fish, cameraMatrix: k, distCoeffs: d,
                                              rvec: &r, tvec: &t)
    #expect(wide.result && wide.inliers.elementCount == world.rows)
    try expect(r, matches: "Generated/poseFishRobustR", tolerance)
    try expect(t, matches: "Generated/poseFishRobustT", tolerance)

    let coincident = try Mat(rows: 6, cols: 1, depth: .float32, channels: 3)
    let pixels = try Mat(rows: 6, cols: 1, depth: .float32, channels: 2)
    var inliers = pin.inliers
    let ok = try CV.solvePnPRansac(coincident, imagePoints: pixels, cameraMatrix: k, distCoeffs: d,
                                    iterationsCount: 1, flags: .p3p, into: &r, tvec: &t, inliers: &inliers)
    let failed = try CV.fisheye.solvePnPRansac(coincident, imagePoints: pixels, cameraMatrix: k, distCoeffs: d,
                                               iterationsCount: 1, flags: .p3p)
    try expectNumbers([ok, inliers.isEmpty, failed.result, failed.inliers.isEmpty].map { $0 ? 1 : 0 }, "poseFailure")
    #expect(r.isEmpty && t.isEmpty && failed.rvec.isEmpty && failed.tvec.isEmpty)
    r = try fixture("Generated/poseGuessR")
    t = try fixture("Generated/poseGuessT")
    let seeded = try CV.solvePnPRansac(coincident, imagePoints: pixels, cameraMatrix: k, distCoeffs: d,
                                       rvec: &r, tvec: &t, iterationsCount: 1, flags: .p3p)
    #expect(!seeded.result)
    try expect(r, matches: "Generated/poseGuessR")
    try expect(t, matches: "Generated/poseGuessT")
  }
}
