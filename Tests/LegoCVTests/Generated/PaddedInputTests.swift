import Foundation
import LegoCV
import Testing

// Use the original views here. The separate kept-argument checks make packed
// copies of borrowed method arguments so they can measure their reference counts.
struct PaddedInputTests {
  func padded(_ image: Mat) throws -> Mat {
    let parent = try CV.copyMakeBorder(image, top: 1, bottom: 1, left: 2, right: 3,
                                        borderType: .constant, value: Scalar(173, 93, 211, 37))
    let view = try parent.region(rows: 1..<(image.rows + 1), cols: 2..<(image.cols + 2))
    #expect(view.bytesPerRow > image.bytesPerRow)
    return view
  }

  @Test func packingCountsChannelsAndReleasesTemporaryPixels() throws {
    // Sum has no output buffer. Exactly one allocation means the wrapper
    // packed this view, and zero means it passed the original pixels.
    for (columns, channels) in [(16, 1), (17, 1), (8, 2), (9, 2), (6, 3), (640, 3)] {
      let owner = try Mat(rows: 4, cols: columns + 2, channels: channels)
      let view = try owner.region(rows: 0..<4, cols: 1..<(columns + 1))
      let count = try allocations { _ = try CV.sum(view) }
      #expect(count == (columns * channels <= 16 ? 1 : 0))
    }
    let view = try padded(Mat(rows: 4, cols: 1, elements: [Int32(1), 2, 3, 4]))
    try expectNoLeaks {
      for _ in 0..<100 { _ = try CV.sum(view) }
      expectAllocationFailure { _ = try CV.sum(view) }
    }
    #expect(try view.elements(as: Int32.self) == [1, 2, 3, 4])
  }

  @Test func rangeWithColumnBounds() throws {
    let patch = try fixture("Generated/patch")
    let low = try Mat(rows: 3, cols: 1, elements: [Int32(12), 43, 9])
    let high = try Mat(rows: 3, cols: 1, elements: [Int32(199), 193, 111])
    try expect(CV.inRange(patch, lowerb: padded(low), upperb: high), matches: "Generated/columnBounds")
    try expect(CV.inRange(patch, lowerb: low, upperb: padded(high)), matches: "Generated/columnBounds")
  }

  @Test func imagesFromStridedBlob() throws {
    let data = try fixture("Generated/blob").elements(as: Float.self)
    var storage = [Float](repeating: -99, count: 3 * 8 * 10)
    for row in 0..<(3 * 8) {
      storage.replaceSubrange((row * 10 + 1)..<(row * 10 + 9), with: data[(row * 8)..<(row * 8 + 8)])
    }
    let parent = try Mat(shape: [1, 3, 8, 10], elements: storage)
    let blob = try parent.region([0..<1, 0..<3, 0..<8, 1..<9])
    #expect(blob.bytesPerRow == 10 * MemoryLayout<Float>.stride)
    let images = try CV.dnn.imagesFromBlob(blob)
    try #require(images.count == 1)
    try expect(images[0], matches: "Generated/plane")
    try expect(blob, matches: "Generated/blob")
  }

  @Test func wideBlobAndMetadataRows() throws {
    // Exercise the wide-input exceptions independently of short-row packing.
    var rows = [Float](repeating: -99, count: 6 * 21)
    for row in 0..<6 {
      for col in 0..<19 { rows[row * 21 + col + 1] = Float(row * 19 + col) - 25.5 }
    }
    let owner = try Mat(shape: [1, 3, 2, 21], elements: rows)
    let view = try owner.region([0..<1, 0..<3, 0..<2, 1..<20])
    for blob in try [view.copy(), view] {
      let images = try CV.dnn.imagesFromBlob(blob)
      try #require(images.count == 1)
      try expect(images[0], matches: "Generated/layout/widePlane")
    }

    let patch = try fixture("Generated/patch")
    let xmp = Array("<x:xmpmeta>sample across two rows</x:xmpmeta>".utf8) + [0]
    let chunk = try Mat(rows: 2, cols: 23, elements: xmp)
    let expected = try fixture("Generated/layout/wideMetadata").elements(as: UInt8.self)
    for metadata in try [chunk, padded(chunk)] {
      let encoded = try CV.imencodeWithMetadata(".png", img: patch, metadataTypes: [.xmp], metadata: [metadata])
      #expect(encoded.result && encoded.buf == expected)
      try withMediaDirectory { directory throws in
        let url = directory.appendingPathComponent("two-rows.png")
        try #require(try CV.imwriteWithMetadata(url.path, img: patch, metadataTypes: [.xmp], metadata: [metadata]))
        #expect(try Data(contentsOf: url) == Data(expected))
      }
    }
  }

  @Test func fisheyeDistortionUsesEveryRow() throws {
    let camera = try fixture("Generated/geometry/k")
    let coefficients = try padded(fixture("Generated/geometry/distortion"))
    let maps = try CV.fisheye.initUndistortRectifyMap(camera, D: coefficients, R: fixture("Generated/geometry/r"),
                                                     P: camera, size: Size(width: 5, height: 3), m1type: MatType(.float32))
    // The rays use a double-precision SVD inverse before rounding each map coordinate to Float.
    let rounding = Tolerance(maximum: 5e-6, share: 1)
    try expect(maps.map1, matches: "Generated/geometry/fishMapX", rounding)
    try expect(maps.map2, matches: "Generated/geometry/fishMapY", rounding)

    let k = try Mat(rows: 3, cols: 3, elements: [4.5, 0, 3.5, 0, 6, 3, 0, 0, 1])
    let d = try Mat(rows: 4, cols: 1, elements: [0.09, -0.06, 0.008, 0.002])
    let corrected = try CV.fisheye.undistortImage(fixture("Generated/patch"), K: k, D: padded(d), knew: k)
    try expect(corrected, matches: "Generated/fisheyeImage")
  }

  @Test func sparseFlowWithPaddedPoints() throws {
    let a = try fixture("video/first"), b = try fixture("video/second")
    let points = try padded(fixture("video/points"))
    var next = Mat()
    func verify(_ result: (status: Mat, err: Mat), _ positions: Mat) throws {
      // Single-precision interpolation differs by one ulp near pixel 30.
      try expect(positions, matches: "video/locations", Tolerance(maximum: 4e-6, share: 1))
      try expect(result.status, matches: "video/status")
      try expect(result.err, matches: "video/error")
    }
    let found = try CV.calcOpticalFlowPyrLK(a, nextImg: b, prevPts: points, nextPts: &next)
    try verify(found, next)
    next = Mat()
    let tracked = try SparsePyrLKOpticalFlow.create().calc(a, nextImg: b, prevPts: points, nextPts: &next)
    try verify(tracked, next)
  }

  @Test func denseFlowWithPaddedImages() throws {
    let a = try fixture("video/first"), b = try fixture("video/second")
    let dis = try DISOpticalFlow.create(preset: .medium)
    var packed = Mat()
    try dis.calc(a, I1: b, flow: &packed)
    // Float pyramid refinement differs by up to 1.365e-5 pixels between
    // the Apple and Linux C++ builds. Changing row stride must be exact.
    try expect(packed, matches: "video/disMedium", Tolerance(maximum: 1.5e-5, share: 1))
    let expected = try packed.elements(as: Float.self)
    for (first, second) in try [(padded(a), b), (a, padded(b))] {
      var flow = Mat()
      try dis.calc(first, I1: second, flow: &flow)
      #expect(flow.shape == packed.shape && flow.channels == packed.channels)
      #expect(try flow.elements(as: Float.self) == expected)
    }
  }

  @Test func exposureCalibrationWithStridedFrames() throws {
    let frames = try (0..<3).map { try fixture("photo/exposure\($0)") }
    let times = try fixture("photo/times")
    let gray = try frames.map { try padded(CV.extractChannel($0, coi: 0)) }
    let debevec = try CV.createCalibrateDebevec(samples: 64, lambda: 5)
    // The Float SVD differs by up to 0.00084 between Accelerate and the Linux solver.
    try expect(debevec.process(gray, times: times), matches: "photo/debevecCurve", Tolerance(maximum: 0.001, share: 1))
    let mixed = try [frames[0], padded(frames[1]), frames[2]]
    let robertson = try CV.createCalibrateRobertson(maxIter: 3, threshold: 0.002)
    // Repeated Float sums can round differently with fused multiply-add.
    let rounding = Tolerance(maximum: 1e-6, share: 1)
    try expect(robertson.process(mixed, times: times), matches: "photo/robertsonCurve", rounding)
    try expect(robertson.getRadiance(), matches: "photo/radiance", rounding)
    for i in mixed.indices { try expect(mixed[i], matches: "photo/exposure\(i)") }
  }

  @Test func mergingUsesTheWholeResponseCurve() throws {
    let frames = try (0..<3).map { try fixture("photo/exposure\($0)") }
    let curve = try padded(fixture("photo/robertsonCurve"))
    let merged = try CV.createMergeRobertson().process(frames, times: fixture("photo/times"), response: curve)
    // The weighted sum of Float radiances can use fused multiply-add.
    try expect(merged, matches: "photo/linearCurveMerge", Tolerance(maximum: 1e-6, share: 1))
  }

  @Test func lookupFromPaddedColumn() throws {
    let codes = (0..<256).map { UInt8(truncatingIfNeeded: $0 * 97 + 11) }
    let table = try Mat(rows: 256, cols: 1, elements: codes)
    try expect(CV.LUT(fixture("Generated/patch"), lut: padded(table)), matches: "Generated/columnLookup")
  }

  @Test func pamWritersReadOnlyTheSelectedPixels() throws {
    let view = try padded(fixture("Generated/patch"))
    let options = [ImwriteFlags.pamTupleType.rawValue, ImwritePAMFlags.rgb.rawValue]
    let bytes = try fixture("imgcodecs/pam-encoded").elements(as: UInt8.self)
    // A one-page vector uses the single-image writer too.
    let buffers = try [
      CV.imencode(".pam", img: view, params: options),
      CV.imencodeWithMetadata(".PAM", img: view, metadataTypes: [], metadata: [], params: options),
      CV.imencodemulti(".pam", imgs: [view], params: options)
    ]
    for encoded in buffers {
      #expect(encoded.result)
      #expect(encoded.buf == bytes)
    }
    try withMediaDirectory { directory throws in
      let file = directory.appendingPathComponent("image.pam")
      try #require(try CV.imwrite(file.path, img: view, params: options))
      #expect(try Data(contentsOf: file) == Data(bytes))
      try #require(try CV.imwriteWithMetadata(file.path, img: view, metadataTypes: [], metadata: [], params: options))
      #expect(try Data(contentsOf: file) == Data(bytes))
      try #require(try CV.imwritemulti(file.path, img: [view], params: options))
      #expect(try Data(contentsOf: file) == Data(bytes))
    }
    try expect(view, matches: "Generated/patch")
  }
}
