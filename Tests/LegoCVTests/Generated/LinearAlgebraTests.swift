import LegoCV
import Testing

@Suite(.checksKeptArguments) struct LinearAlgebraTests {
  // Matrix decompositions accumulate Double rounding from products, square roots and normalization.
  // The small systems have well-separated eigenvalues and singular values.
  private let rounding = Tolerance(maximum: 1e-11, share: 1)

  @Test func symmetricAndGeneralSystems() throws {
    let a = try Mat(rows: 3, cols: 3, elements: [6.0, 2, -1, 2, 5, 1, -1, 1, 4])
    let b = try Mat(rows: 3, cols: 3, elements: [1.0, 4, 2, 0, 7, -1, 0, 0, -3])
    let inverse = try CV.invert(a, flags: .cholesky)
    try expect(inverse.dst, matches: "core/inverse", rounding)
    let symmetric = try CV.eigen(a)
    try expect(symmetric.eigenvalues, matches: "core/eigenvalues", rounding)
    try expect(symmetric.eigenvectors, matches: "core/eigenvectors", rounding)
    let general = try CV.eigenNonSymmetric(b)
    try expect(general.eigenvalues, matches: "core/generalValues", rounding)
    try expect(general.eigenvectors, matches: "core/generalVectors", rounding)
    let first = try Mat(rows: 1, cols: 3, elements: [2.0, 0, -3])
    let second = try Mat(rows: 1, cols: 3, elements: [-1.5, 1, 4])
    let diagonal = try CV.trace(b)
    let values = try [inverse.result, symmetric.result ? 1 : 0, CV.determinant(a), diagonal.v0, diagonal.v1,
                      diagonal.v2, diagonal.v3, CV.Mahalanobis(first, second, icovar: a)]
    try expectNumbers(values, "math/systems", tolerance: rounding.maximum)
    var copy = b
    try CV.completeSymm(&copy)
    try expect(copy, matches: "core/symmetric")
    try expect(CV.sortIdx(b, flags: [.everyRow, .descending]), matches: "core/order")
    let rows = try Mat(rows: 3, cols: 4, elements: [Int32(7), -4, 6, 2, 5, 8, 2, 9, 3, 1, 5, 0])
    try expect(CV.sortIdx(rows, flags: .everyColumn), matches: "core/columnOrder")
    var identity = try Mat(rows: 3, cols: 5, channels: 2, elements: [Float](repeating: 31, count: 30))
    try CV.setIdentity(&identity, s: Scalar(1.5, -2.25))
    try expect(identity, matches: "core/identity")
    #expect(throws: OpenCVError.self) { try CV.eigen(first) }
    #expect(throws: OpenCVError.self) { try CV.invert(second) }
  }

  @Test func rectangularSVDAndTwoRightHandSides() throws {
    let data = try fixture("core/observations"), offset = try fixture("core/offset")
    try expect(CV.mulTransposed(data, aTa: true, delta: offset, scale: 0.125), matches: "core/gram")
    let svd = try CV.SVDecomp(data)
    try expect(svd.w, matches: "core/weights", rounding)
    try expect(svd.u, matches: "core/left", rounding)
    try expect(svd.vt, matches: "core/right", rounding)
    let rhs = try Mat(rows: 5, cols: 2, elements: [1.0, 9, 3, -1, 8, 0, 2, 4, -3, 2])
    try expect(CV.SVBackSubst(svd.w, u: svd.u, vt: svd.vt, rhs: rhs), matches: "core/backSubstitution", rounding)
  }

  @Test func principalComponentsByCountAndRetainedVariance() throws {
    let data = try fixture("core/observations"), offset = try fixture("core/offset")
    var mean = Mat()
    try expect(CV.PCACompute(data, mean: &mean, maxComponents: 1), matches: "core/pcaVector", rounding)
    try expect(mean, matches: "core/pcaMean", rounding)
    mean = Mat()
    let fixed = try CV.PCACompute2(data, mean: &mean, maxComponents: 1)
    try expect(fixed.eigenvectors, matches: "core/pcaVector", rounding)
    try expect(fixed.eigenvalues, matches: "core/pcaValue", rounding)
    try expect(mean, matches: "core/pcaMean", rounding)
    mean = offset
    try expect(CV.PCACompute(data, mean: &mean, retainedVariance: 0.89), matches: "core/pcaVectors", rounding)
    try expect(mean, matches: "core/pcaSupplied")
    mean = offset
    let retained = try CV.PCACompute2(data, mean: &mean, retainedVariance: 0.89)
    try expect(retained.eigenvectors, matches: "core/pcaVectors", rounding)
    try expect(retained.eigenvalues, matches: "core/pcaValues", rounding)
    try expect(mean, matches: "core/pcaSupplied")
    let projected = try CV.PCAProject(data, mean: mean, eigenvectors: retained.eigenvectors)
    try expect(projected, matches: "core/scores", rounding)
    try expect(CV.PCABackProject(projected, mean: mean, eigenvectors: retained.eigenvectors),
               matches: "core/reconstructed", rounding)
  }

  @Test func rootsLinearProgramsAndAssignment() throws {
    let cubic = try Mat(rows: 1, cols: 4, elements: [1.0, -2, -5, 6])
    let polynomial = try Mat(rows: 4, cols: 1, elements: [6.0, -5, -2, 1])
    let real = try CV.solveCubic(cubic)
    let complex = try CV.solvePoly(polynomial, maxIters: 60)
    // The cubic uses trigonometric functions. solvePoly reports a final iterative correction.
    try expect(real.roots, matches: "core/cubic", rounding)
    try expect(complex.roots, matches: "core/polynomial", rounding)
    let objective = try Mat(rows: 1, cols: 2, elements: [2.0, 3])
    let constraints = try Mat(rows: 3, cols: 3, elements: [1.0, 0, 4, 0, 1, 3, 1, 1, 5])
    let best = try CV.solveLP(objective, constr: constraints, constrEps: 1e-8)
    try expect(best.z, matches: "core/optimum")
    let unbounded = try Mat(rows: 1, cols: 3, elements: [1.0, 0, 5])
    var z = best.z
    let failure = try CV.solveLP(objective, constr: unbounded, into: &z)
    let cost = try Mat(rows: 3, cols: 4, elements: [7.0, 9, 4, 2, 3, 2, 11, 5, 1, 6, 7, 8])
    let match = try CV.linearAssignment(cost, costThreshold: 4.5)
    let results = [Double(real.result), complex.result, Double(best.result.rawValue), Double(failure.rawValue),
                   z.isEmpty ? 1 : 0, match.result]
    try expectNumbers(results + match.assignment.map(Double.init), "math/solvers", tolerance: rounding.maximum)
    #expect(throws: OpenCVError.self) { try CV.solveLP(cost, constr: unbounded) }
  }
}
