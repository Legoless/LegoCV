import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct PhotoTests {
  @Test func editingDoesNotModifyASharedMask() throws {
    let source = try fixture("input/scene").region(rows: 5..<25, cols: 6..<30).copy()
    var mask = try Mat(rows: 20, cols: 24)
    try CV.rectangle(&mask, rec: Rect(x: 2, y: 3, width: 18, height: 15), color: Scalar(255), thickness: -1)
    let before = try mask.elements(as: UInt8.self)
    let shared = mask
    _ = try CV.colorChange(source, mask: mask, red_mul: 1.4, green_mul: 0.8, blue_mul: 1.2)
    #expect(try shared.elements(as: UInt8.self) == before)
  }
}
