import Foundation
import Testing
@testable import LegoCV

func withMediaDirectory(_ body: (URL) throws -> Void) throws {
  let files = FileManager.default
  let directory = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try files.createDirectory(at: directory, withIntermediateDirectories: false)
  defer { try? files.removeItem(at: directory) }
  try body(directory)
}

/// Exercise Swift's raw-value initializers, including types for backends that are absent.
func expectMediaEnums(_ cases: [any OpenCVEnum], _ name: String) throws {
  let raw = try fixture("Generated/\(name)").elements(as: Double.self).map(Int.init)
  try #require(raw.count == cases.count)
  func check<E: OpenCVEnum>(_ value: E, _ number: Int) {
    #expect(value.rawValue == number)
    #expect(E(rawValue: number) == value)
  }
  for (value, number) in zip(cases, raw) { check(value, number) }
}
