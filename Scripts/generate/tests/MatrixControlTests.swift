// Generated into the instrumented package only.
import CLegoCVTesting
import Testing

struct MatrixControlTests {
  @Test func changesOutsideAnInputAreDetected() {
    #expect(lcvt_detects_guard_write(0))
    #expect(lcvt_detects_guard_write(3))
  }

  @Test func reusedDestinationsReceiveTheFillPattern() {
    #expect(lcvt_detects_unwritten_reuse())
  }
}
