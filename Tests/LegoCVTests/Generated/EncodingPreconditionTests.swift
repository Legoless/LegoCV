import Foundation
import Testing
@testable import LegoCV

extension PreconditionTests {
  @Test func pngFramesMustShareDimensionsAndType() throws {
    let first = try fixture("Generated/patch")
    let second = try Mat(rows: first.rows, cols: first.cols, channels: first.channels)
    let smaller = try first.region(rows: 0..<(first.rows - 1), cols: 0..<first.cols)
    let gray = try ones(first.rows, first.cols)
    let deeper = try Mat(rows: first.rows, cols: first.cols, depth: .uint16, channels: first.channels)
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".PnG")
    defer { try? FileManager.default.removeItem(at: file) }
    var animation = try CV.Animation()
    animation.durations = [40, 100]
    for wrong in [smaller, gray, deeper] {
      animation.frames = [first, wrong]
      rejected { _ = try CV.imencodemulti(".png", imgs: animation.frames) }
      rejected { _ = try CV.imwritemulti(file.path, img: animation.frames) }
      rejected { _ = try CV.imencodeanimation(".PNG", animation: animation) }
      rejected { _ = try CV.imwriteanimation(file.path, animation: animation) }
      #expect(!FileManager.default.fileExists(atPath: file.path))
    }

    animation.frames = [first, second]
    let encoded = try CV.imencodemulti(".png", imgs: animation.frames)
    try #require(encoded.result && !encoded.buf.isEmpty)
    #expect(try CV.imwritemulti(file.path, img: animation.frames))
    #expect(try Data(contentsOf: file) == Data(encoded.buf))
    let movie = try CV.imencodeanimation(".png", animation: animation)
    try #require(movie.result && !movie.buf.isEmpty)
    #expect(try CV.imwriteanimation(file.path, animation: animation))
    #expect(try Data(contentsOf: file) == Data(movie.buf))
    // TIFF pages can have different sizes.
    #expect(try CV.imencodemulti(".tiff", imgs: [first, smaller]).result)
  }
}
