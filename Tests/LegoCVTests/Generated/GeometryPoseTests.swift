import Testing
import LegoCV

@Suite(.checksKeptArguments) struct GeometryPoseTests {
  @Test func threePointsNeedTheInitialPose() throws {
    let world = try Mat(rows: 3, cols: 3, elements: [0.0, 0, 0, 1, 0, 1, 0, 2, -1])
    let image = try Mat(rows: 3, cols: 2, elements: [31.0, 21, 51, 21, 31, 69])
    let camera = try Mat(rows: 3, cols: 3, elements: [120.0, 0, 31, 0, 96, 21, 0, 0, 1])
    var r = try Mat(rows: 3, cols: 1, elements: [0.01, 0, 0])
    var t = try Mat(rows: 3, cols: 1, elements: [0.1, 0, 4.9])
    let original = r
    let solved = try CV.solvePnP(world, imagePoints: image, cameraMatrix: camera, distCoeffs: Mat(),
                                 rvec: &r, tvec: &t)
    try expectNumbers([solved ? 1 : 0], "geometry/initialPose")
    // The near-zero Rodrigues vector amplifies the last update of this minimal fit.
    // The built-in solver differs from LAPACK by up to 5e-8 on x86_64.
    let pose = Tolerance(maximum: 1e-7, share: 1)
    try expect(r, matches: "Generated/geometry/initialRotation", pose)
    try expect(t, matches: "Generated/geometry/initialTranslation", pose)
    #expect(try original.elements(as: Double.self) == [0.01, 0, 0])
    #expect(throws: CVError.self) {
      try CV.solvePnP(world, imagePoints: image, cameraMatrix: camera, distCoeffs: Mat())
    }
    var empty = Mat()
    #expect(throws: CVError.self) {
      try CV.solvePnPRansac(world, imagePoints: image, cameraMatrix: camera, distCoeffs: Mat(),
                            rvec: &empty, tvec: &t)
    }
  }
}
