import Testing
@testable import LegoCV

extension PreconditionTests {
  private func calib(_ name: String) throws -> Mat { try fixture("Generated/calib/\(name)") }

  private func views(_ name: String) throws -> [Mat] {
    let stack = try calib(name)
    let shape = Array(stack.shape.dropFirst())
    return try (0..<stack.shape[0]).map { i in
      try stack.region([i..<(i + 1)] + shape.map { 0..<$0 }).reshaped(to: shape).copy()
    }
  }

  @Test func everyFisheyeViewPairsItsPoints() throws {
    let board = try calib("board"), left = try views("wideLeft"), right = try views("wideRight")
    let objects = Array(repeating: board, count: left.count)
    let size = Size(width: 320, height: 240)
    let criteria = TermCriteria(type: .count, maxCount: 2, epsilon: 0)
    func single(_ objects: [Mat], _ images: [Mat], _ criteria: TermCriteria = criteria) throws {
      var k = try calib("k1"), d = try calib("f1")
      _ = try CV.fisheye.calibrate(objects, imagePoints: images, imageSize: size, K: &k, D: &d,
                                   flags: [.useIntrinsicGuess, .fixSkew], criteria: criteria)
    }
    func extended(_ objects: [Mat], _ first: [Mat], _ second: [Mat], _ criteria: TermCriteria = criteria) throws {
      var k = try calib("k1"), d = try calib("f1"), l = try calib("k2"), e = try calib("f2")
      _ = try CV.fisheye.stereoCalibrateExtended(objects, imagePoints1: first, imagePoints2: second,
                                                 K1: &k, D1: &d, K2: &l, D2: &e, imageSize: size, criteria: criteria)
    }
    func pair(_ objects: [Mat], _ first: [Mat], _ second: [Mat], _ criteria: TermCriteria = criteria) throws {
      var k = try calib("k1"), d = try calib("f1"), l = try calib("k2"), e = try calib("f2")
      _ = try CV.fisheye.stereoCalibrate(objects, imagePoints1: first, imagePoints2: second,
                                         K1: &k, D1: &d, K2: &l, D2: &e, imageSize: size, criteria: criteria)
    }
    func replacing(_ views: [Mat], _ last: Mat) -> [Mat] { views.dropLast() + [last] }
    let flat = try board.reshaped(to: [board.elementCount, 1], channels: 1)
    let fewer = try board.region(rows: 0..<1, cols: 0..<(board.cols - 1))
    for invalid in [flat, fewer, Mat(), left[0]] {
      rejected { try single(replacing(objects, invalid), left) }
      for solve in [pair, extended] { rejected { try solve(replacing(objects, invalid), left, right, criteria) } }
    }
    let short = try left[0].region(rows: 0..<1, cols: 0..<(left[0].cols - 1))
    for invalid in try [short, left[0].reshaped(to: [1, left[0].elementCount], channels: 1), Mat(), board] {
      rejected { try single(objects, replacing(left, invalid)) }
      for solve in [pair, extended] {
        rejected { try solve(objects, replacing(left, invalid), right, criteria) }
        rejected { try solve(objects, left, replacing(right, invalid), criteria) }
      }
    }
    rejected { try single(objects, left.dropLast()) }
    // Nothing would ever end these loops.
    rejected { try single(objects, left, TermCriteria()) }
    for solve in [pair, extended] { rejected { try solve(objects, left, right, TermCriteria()) } }

    // Views may differ in precision and in the direction of their vectors.
    let column = try board.reshaped(to: [board.cols, 1])
    let single32 = try Mat(rows: 1, cols: board.cols, channels: 3, elements: doubles(board).map(Float.init))
    try single(replacing(objects, column), replacing(left, left[left.count - 1].reshaped(to: [left[0].cols, 1])))
    try single(replacing(objects, single32), left)
    for solve in [pair, extended] { try solve(objects, left, right, criteria) }
  }

  @Test func visibleViewsNeedFinitePoints() throws {
    let mask = try calib("visibility"), models = try calib("models")
    let board = try calib("board"), observations = try [views("left"), views("right")]
    let objects = Array(repeating: board, count: observations[0].count)
    let size = Size(width: 320, height: 240)
    func solve(_ objects: [Mat], _ observations: [[Mat]], extended: Bool = false) throws -> Double {
      var ks = try [calib("k1"), calib("k2")], ds = try [calib("d1"), calib("d2")], rs = [Mat](), ts = [Mat]()
      if extended {
        return try CV.calibrateMultiviewExtended(objects, imagePoints: observations, imageSize: [size, size],
                                                 detectionMask: mask, models: models, ks: &ks, distortions: &ds, rs: &rs,
                                                 ts: &ts, flags: .useIntrinsicGuess).result
      }
      return try CV.calibrateMultiview(objects, imagePoints: observations, imageSize: [size, size], detectionMask: mask,
                                       models: models, ks: &ks, distortions: &ds, rs: &rs, ts: &ts,
                                       flags: .useIntrinsicGuess)
    }
    let frames = objects.indices, seen = try mask.elements(as: UInt8.self)
    let missing = try Mat(rows: 1, cols: board.cols, channels: 2, elements: [Float](repeating: .nan, count: 2 * board.cols))
    let short = try observations[0][0].region(rows: 0..<1, cols: 0..<(board.cols - 1))
    for invalid in [missing, short, Mat()] {
      var all = observations
      let visible = try #require(frames.first { seen[frames.count + $0] != 0 })
      all[1][visible] = invalid
      for form in [false, true] { rejected { _ = try solve(objects, all, extended: form) } }
    }
    for invalid in try [board.region(rows: 0..<1, cols: 0..<(board.cols - 1)), Mat()] {
      rejected { _ = try solve(objects.dropLast() + [invalid], observations) }
    }
    // A point list can be a region of a larger matrix.
    let columns = try observations.map { camera in
      try camera.map { try paddedCameraRows($0.reshaped(to: [board.cols, 2], channels: 1)) }
    }
    for form in [false, true] {
      try expectNumbers([solve(objects, columns, extended: form)], "calib/multiRMS", tolerance: 2e-6)
    }
    // OpenCV ignores the points of a frame that the camera didn't see.
    for invalid in [missing, Mat()] {
      var all = observations
      for (camera, frame) in [0, 1].flatMap({ c in frames.map { (c, $0) } }) where seen[camera * frames.count + frame] == 0 {
        all[camera][frame] = invalid
      }
      try expectNumbers([solve(objects, all)], "calib/multiRMS", tolerance: 2e-6)
    }
  }
}
