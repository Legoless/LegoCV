import Bridge
import Testing

private struct OpenCVError: Error, Equatable {
  let code: Int32
}

private func converted(empty: Bool) throws(OpenCVError) -> Int32 {
  let value = gray(empty ? 1 : 0)
  guard value >= 0 else { throw OpenCVError(code: value) }
  return value
}

@Test func colorAndResize() throws {
  #expect(try converted(empty: false) == 22)
}

@Test func emptyInput() {
  #expect(throws: OpenCVError(code: -215)) { try converted(empty: true) }
}

@Test func orb() { #expect(corners() > 0) }
@Test func zeroRotation() { #expect(rotation() == 1) }
@Test func pointCloudBounds() { #expect(bounds() == 1) }
@Test func dnnInput() { #expect(blob() == 1) }
@Test func videoBackends() { #expect(backends() == 1) }

@Test func jpeg() {
  // Allow two levels of error for JPEG colour quantisation.
  #expect((0...2).contains(roundTrip(".jpg")))
}

@Test(arguments: [".png", ".webp", ".tiff"])
func losslessCodec(_ format: String) {
  #expect(roundTrip(format) == 0)
}
