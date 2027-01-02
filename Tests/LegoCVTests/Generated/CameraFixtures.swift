@testable import LegoCV
import Testing

/// Run a native reference case with packed inputs and with views cut from wider matrices.
enum CameraRows: CaseIterable, Sendable {
  case packed, padded

  func input(_ source: Mat) throws -> Mat {
    if self == .packed { return source }
    // OpenCV's one-dimensional point vectors need an explicit column to take a region.
    let matrix = try source.shape.count == 1 ? source.reshaped(to: [source.shape[0], 1]) : source
    try #require(matrix.rows > 1)
    return try paddedCameraRows(matrix)
  }

  func geometry(_ name: String) throws -> Mat {
    try input(fixture("Generated/geometry/\(name)"))
  }
}

/// A view with the input's pixels and an extra element between successive rows.
func paddedCameraRows(_ source: Mat) throws -> Mat {
  let wider = try CV.copyMakeBorder(source, top: 0, bottom: 0, left: 0, right: 1,
                                    borderType: .constant, value: Scalar(-1))
  let view = try wider.region(rows: 0..<source.rows, cols: 0..<source.cols)
  try #require(view.bytesPerRow > source.bytesPerRow)
  return view
}

/// The check for kept arguments passes a packed copy. Without it a region reaches OpenCV as it is.
func withoutCopiedArguments<Result>(_ body: () throws -> Result) throws -> Result {
  try Mat.$keptArgumentHandler.withValue(nil, operation: body)
}

/// The C++ program stacks equal-shaped matrices along an extra leading dimension.
func expectViews(
  _ matrices: [Mat], matches name: String, _ tolerance: Double,
  sourceLocation: SourceLocation = #_sourceLocation
) throws {
  let stack = try fixture("Generated/\(name)")
  try #require(stack.shape.first == matrices.count, "\(name) count", sourceLocation: sourceLocation)
  let reference = try doubles(stack)
  for (index, matrix) in matrices.enumerated() {
    try #require([matrices.count] + matrix.shape == stack.shape, "\(name) shape", sourceLocation: sourceLocation)
    try #require(matrix.channels == stack.channels && matrix.depth == stack.depth,
                 "\(name) type", sourceLocation: sourceLocation)
    let values = try doubles(matrix)
    let expected = reference[(index * values.count)..<((index + 1) * values.count)]
    let differences = zip(values, expected).map { abs($0 - $1) }
    #expect(differences.allSatisfy { $0 <= tolerance },
            "\(name)[\(index)] differs by up to \(differences.max() ?? 0)", sourceLocation: sourceLocation)
  }
}

/// A homogeneous vector or projective matrix and any nonzero multiple encode
/// the same result. Use the largest reference coefficient to fix the scale.
func expectProjective(
  _ matrix: Mat, matches name: String, tolerance: Double, sourceLocation: SourceLocation = #_sourceLocation
) throws {
  let reference = try fixture("Generated/\(name)")
  try #require(matrix.shape == reference.shape && matrix.channels == reference.channels && matrix.depth == reference.depth,
               "\(name) layout", sourceLocation: sourceLocation)
  let a = try doubles(matrix), b = try doubles(reference)
  let i = try #require(b.indices.max { abs(b[$0]) < abs(b[$1]) }, sourceLocation: sourceLocation)
  try #require(a[i] != 0 && b[i] != 0, sourceLocation: sourceLocation)
  let differences = a.indices.map { abs(a[$0] / a[i] - b[$0] / b[i]) }
  #expect(differences.allSatisfy { $0 <= tolerance },
          "\(name) differs by up to \(differences.max() ?? 0)", sourceLocation: sourceLocation)
}
