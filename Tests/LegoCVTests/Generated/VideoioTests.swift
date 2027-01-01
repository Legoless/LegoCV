import Testing
@testable import LegoCV

@Suite(.checksKeptArguments) struct VideoioTests {
  @Test func waitAnyRejectsUnopenedStreams() throws {
    // OpenCV asserts on an empty vector, but dereferences a closed backend without checking it.
    #expect(throws: CVError.self) { try VideoCapture.waitAny([]) }
    let closed = try VideoCapture()
    #expect(throws: CVError.self) { try VideoCapture.waitAny([closed], timeoutNs: 123_456) }
    #expect(try !closed.isOpened())
  }
}
