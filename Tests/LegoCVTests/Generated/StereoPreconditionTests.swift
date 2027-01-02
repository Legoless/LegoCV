import Testing
@testable import LegoCV

extension PreconditionTests {
  private func noise(_ rows: Int, _ cols: Int, _ channels: Int = 1) throws -> Mat {
    try Mat(rows: rows, cols: cols, channels: channels,
            elements: (0..<(rows * cols * channels)).map { UInt8(truncatingIfNeeded: $0 &* 37 ^ ($0 / 7)) })
  }

  @Test func blockMatchingFiltersWithinTheImage() throws {
    let image = try noise(9, 40)
    let matcher = try StereoBM.create(numDisparities: 16, blockSize: 5)
    try matcher.setPreFilterType(.normalizedResponse)
    try matcher.setPreFilterSize(21)
    rejected { _ = try matcher.compute(image, right: image) }
    try matcher.setPreFilterSize(19)
    #expect(try matcher.compute(image, right: image).shape == image.shape)
    // The Sobel filter ignores the size.
    try matcher.setPreFilterSize(255)
    try matcher.setPreFilterType(.xSobel)
    #expect(try matcher.compute(image, right: image).shape == image.shape)
  }

  @Test func semiGlobalMatchingNeedsRoomForItsBlocks() throws {
    let image = try noise(40, 40)
    func match(_ image: Mat, _ mode: StereoSGBM.Mode, _ block: Int, disparities: Int = 16, minimum: Int = 0) throws -> Mat {
      try StereoSGBM.create(minDisparity: minimum, numDisparities: disparities, blockSize: block, mode: mode)
        .compute(image, right: image)
    }
    let modes = [StereoSGBM.Mode.sgbm, .hh, .sgbm3Way, .hh4]
    // 24 columns have a full range of disparities, so half a block can't be wider than 23.
    for mode in [StereoSGBM.Mode.sgbm3Way, .hh4] {
      rejected { _ = try match(image, mode, 49) }
      #expect(try match(image, mode, 47).shape == image.shape)
    }
    rejected { _ = try match(image, .sgbm3Way, 3, disparities: 48) }
    // The other modes mark each pixel as unmatched when no column is left.
    #expect(try match(image, .hh4, 3, disparities: 48).elements(as: Int16.self).allSatisfy { $0 == -16 })
    for mode in modes {
      for disparities in [0, -16] { rejected { _ = try match(image, mode, 3, disparities: disparities) } }
      // The range from -32 to -17 leaves eight columns.
      rejected { _ = try match(image, mode, 21, minimum: -32) }
      #expect(try match(image, mode, 3, minimum: -32).shape == image.shape)
      for channels in [2, 4] { rejected { _ = try match(noise(40, 40, channels), mode, 3) } }
      #expect(try match(noise(40, 40, 3), mode, 3).shape == image.shape)
    }
  }

  @Test func stereoCamerasHaveOneChannelAndDisparitiesTwoDimensions() throws {
    let k = try fixture("Generated/poseCamera")
    let r = try Mat(rows: 3, cols: 1, depth: .float64), t = try Mat(rows: 3, cols: 1, elements: [Double(-1), 0, 0])
    func rectify(_ first: Mat, _ second: Mat, _ distortion: Mat = Mat()) throws -> Mat {
      try CV.stereoRectify(first, distCoeffs1: Mat(), cameraMatrix2: second, distCoeffs2: distortion,
                           imageSize: Size(width: 160, height: 120), R: r, T: t).Q
    }
    let wide = try Mat(rows: 3, cols: 3, depth: .float64, channels: 2)
    rejected { _ = try rectify(wide, k) }
    rejected { _ = try rectify(k, wide) }
    rejected { _ = try rectify(k, k, Mat(rows: 8, cols: 1, depth: .float64, channels: 2)) }
    #expect(try rectify(k, k, Mat(rows: 14, cols: 1, depth: .float32)).shape == [4, 4])

    var volume = try Mat(shape: [2, 3, 4], depth: .int16)
    rejected { try CV.validateDisparity(&volume, cost: volume, minDisparity: 0, numberOfDisparities: 16) }
    var empty = try Mat(rows: 0, cols: 4, depth: .int16)
    try CV.validateDisparity(&empty, cost: empty, minDisparity: 0, numberOfDisparities: 16)
  }
}
