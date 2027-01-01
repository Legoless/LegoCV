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
}
