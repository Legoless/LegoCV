import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct PanoramaTests {
  private func crops() throws -> [Mat] {
    var pixels = [UInt8]()
    pixels.reserveCapacity(112 * 168 * 3)
    var state: UInt32 = 783
    for y in 0..<112 {
      for x in 0..<168 {
        state = 1_664_525 &* state &+ 1_013_904_223
        let sample = Int(state >> 24)
        pixels += [UInt8(sample), UInt8(truncatingIfNeeded: sample + 2 * x), UInt8(truncatingIfNeeded: 2 * y + sample)]
      }
    }
    let picture = try Mat(rows: 112, cols: 168, channels: 3, elements: pixels)
    return try [picture.region(rows: 0..<112, cols: 0..<128).copy(), picture.region(rows: 0..<112, cols: 40..<168).copy()]
  }

  private func settings(_ stitcher: Stitcher) throws -> [Double] {
    try [stitcher.registrationResol(), stitcher.seamEstimationResol(), stitcher.compositingResol(),
         stitcher.panoConfidenceThresh(), stitcher.waveCorrection() ? 1 : 0,
         Double(stitcher.interpolationFlags().rawValue), stitcher.workScale()]
  }

  private func configured(_ mode: Stitcher.Mode) throws -> Stitcher {
    let stitcher = try Stitcher.create(mode: mode)
    try stitcher.setRegistrationResol(0.25)
    try stitcher.setSeamEstimationResol(0.18)
    try stitcher.setCompositingResol(0.12)
    try stitcher.setPanoConfidenceThresh(0.5)
    try stitcher.setInterpolationFlags(.nearest)
    try stitcher.setWaveCorrection(mode == .panorama)
    return stitcher
  }

  @Test func defaultsAndInsufficientImages() throws {
    let stitcher = try Stitcher.create()
    try expectNumbers(settings(stitcher), "stitching/defaults")
    let failed = try stitcher.stitch([fixture("input/scene")])
    try expectMediaEnums([failed.result, Stitcher.Status.ok, Stitcher.Mode.scans], "stitching/status")
    #expect(failed.result == .needMoreImages)
    #expect(failed.pano.isEmpty)
    let one = try [fixture("input/scene")]
    #expect(try stitcher.stitch(one, masks: nil).result == failed.result)
    #expect(try stitcher.estimateTransform(one, masks: nil) == failed.result)
    #expect(throws: OpenCVError.self) { try stitcher.composePanorama() }
    #expect(throws: OpenCVError.self) { try Stitcher.create(mode: .other(99)) }
  }

  @Test(arguments: [Stitcher.Mode.panorama, .scans])
  func overlappingCropsAndReplacementImages(_ mode: Stitcher.Mode) throws {
    var images = try crops()
    let masks = try [Mat](repeating: Mat(rows: 112, cols: 128, elements: [UInt8](repeating: 255, count: 112 * 128)), count: 2)
    let name = mode == .panorama ? "stitching/panorama" : "stitching/scans"
    let stitcher = try configured(mode)
    try CV.setRNGSeed(823)
    try #require(try stitcher.estimateTransform(images, masks: masks) == .ok)
    try expectNumbers(settings(stitcher), name + "Settings")
    try expectNumbers(stitcher.component().map(Double.init), name + "Component")
    let cameras = try stitcher.cameras()
    try #require(cameras.count == 2)
    for (i, camera) in cameras.enumerated() {
      let prefix = name + String(i)
      // Bundle adjustment uses different SVD implementations. Focal estimates
      // vary by less than 0.00004 pixels and Float rotations by about one ulp.
      try expectNumbers([camera.focal, camera.aspect, camera.ppx, camera.ppy], prefix, tolerance: 5e-5)
      try expect(camera.R, matches: prefix + "Rotation", Tolerance(maximum: 3e-7, share: 1))
      try expect(camera.t, matches: prefix + "Translation")
    }
    // The stitcher must own the first set while the caller edits and releases it.
    try CV.setIdentity(&images[0], s: Scalar(0))
    images = try crops()
    let first = try stitcher.composePanorama()
    try #require(first.result == .ok)
    try expect(first.pano, matches: name)
    #expect(throws: OpenCVError.self) { try stitcher.composePanorama() }
    let replacement = try stitcher.composePanorama(images)
    try #require(replacement.result == .ok)
    try expect(replacement.pano, matches: name)
    try expect(first.pano, matches: name)

    let direct = try configured(mode)
    try CV.setRNGSeed(823)
    let result = try mode == .panorama ? direct.stitch(images) : direct.stitch(images, masks: masks)
    try #require(result.result == .ok)
    try expect(result.pano, matches: name)
  }
}
