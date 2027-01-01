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
}
