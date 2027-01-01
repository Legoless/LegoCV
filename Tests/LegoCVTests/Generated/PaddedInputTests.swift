import LegoCV
import Testing

// Use the original views here. The separate kept-argument checks make packed
// copies of borrowed method arguments so they can measure their reference counts.
struct PaddedInputTests {
  private func padded(_ image: Mat) throws -> Mat {
    let parent = try CV.copyMakeBorder(image, top: 1, bottom: 1, left: 2, right: 3,
                                        borderType: .constant, value: Scalar(173, 93, 211, 37))
    let view = try parent.region(rows: 1..<(image.rows + 1), cols: 2..<(image.cols + 2))
    #expect(view.bytesPerRow > image.bytesPerRow)
    return view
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
}
