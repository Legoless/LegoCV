#include "Bindings.hpp"

#include <opencv2/core/optim.hpp>

namespace generated {
namespace {

void systems(Fixtures &f) {
  using namespace cv;
  const Mat a = Mat_<double>({3, 3}, {6, 2, -1, 2, 5, 1, -1, 1, 4});
  const Mat b = Mat_<double>({3, 3}, {1, 4, 2, 0, 7, -1, 0, 0, -3});
  Mat r, s;
  const double inverted = invert(a, r, DECOMP_CHOLESKY);
  f.write("core/inverse", r);
  const bool solved = eigen(a, r, s);
  f.write("core/eigenvalues", r);
  f.write("core/eigenvectors", s);
  eigenNonSymmetric(b, r, s);
  f.write("core/generalValues", r);
  f.write("core/generalVectors", s);
  const Mat first = Mat_<double>({1, 3}, {2, 0, -3});
  const Mat second = Mat_<double>({1, 3}, {-1.5, 1, 4});
  const auto diagonal = trace(b);
  numbers(f, "math/systems", {inverted, double(solved), determinant(a), diagonal[0], diagonal[1],
                              diagonal[2], diagonal[3], Mahalanobis(first, second, a)});
  r = b.clone();
  completeSymm(r);
  f.write("core/symmetric", r);
  Mat identity(3, 5, CV_32FC2, Scalar(31, 23));
  setIdentity(identity, Scalar(1.5, -2.25));
  f.write("core/identity", identity);
  sortIdx(b, r, SORT_EVERY_ROW | SORT_DESCENDING);
  f.write("core/order", r);
  const Mat rows = Mat_<int>({3, 4}, {7, -4, 6, 2, 5, 8, 2, 9, 3, 1, 5, 0});
  sortIdx(rows, r, SORT_EVERY_COLUMN | SORT_ASCENDING);
  f.write("core/columnOrder", r);
}

void components(Fixtures &f) {
  using namespace cv;
  const Mat data = Mat_<double>({5, 3}, {1, 3, 0, 4, -2, 6, 8, 1, 3, 4, 9, -1, 2, 0, 2});
  const Mat offset = Mat_<double>({1, 3}, {1, 2, -1});
  f.write("core/observations", data);
  f.write("core/offset", offset);
  Mat out;
  mulTransposed(data, out, true, offset, 0.125);
  f.write("core/gram", out);
  Mat w, u, vt;
  SVDecomp(data, w, u, vt);
  f.write("core/weights", w);
  f.write("core/left", u);
  f.write("core/right", vt);
  const Mat rhs = Mat_<double>({5, 2}, {1, 9, 3, -1, 8, 0, 2, 4, -3, 2});
  SVBackSubst(w, u, vt, rhs, out);
  f.write("core/backSubstitution", out);

  Mat mean, vectors, values;
  PCACompute(data, mean, vectors, values, 1);
  f.write("core/pcaMean", mean);
  f.write("core/pcaVector", vectors);
  f.write("core/pcaValue", values);
  mean = offset.clone();
  PCACompute(data, mean, vectors, values, 0.89);
  f.write("core/pcaSupplied", mean);
  f.write("core/pcaVectors", vectors);
  f.write("core/pcaValues", values);
  Mat scores;
  PCAProject(data, mean, vectors, scores);
  f.write("core/scores", scores);
  PCABackProject(scores, mean, vectors, out);
  f.write("core/reconstructed", out);
}

void solvers(Fixtures &f) {
  using namespace cv;
  const Mat cubic = Mat_<double>({1, 4}, {1, -2, -5, 6});
  const Mat polynomial = Mat_<double>({4, 1}, {6, -5, -2, 1});
  Mat roots;
  const int count = solveCubic(cubic, roots);
  f.write("core/cubic", roots);
  const double change = solvePoly(polynomial, roots, 60);
  f.write("core/polynomial", roots);
  const Mat objective = Mat_<double>({1, 2}, {2, 3});
  const Mat constraints = Mat_<double>({3, 3}, {1, 0, 4, 0, 1, 3, 1, 1, 5});
  Mat z;
  const int status = solveLP(objective, constraints, z, 1e-8);
  f.write("core/optimum", z);
  const Mat unbounded = Mat_<double>({1, 3}, {1, 0, 5});
  Mat empty;
  const int failure = solveLP(objective, unbounded, empty);
  const Mat cost = Mat_<double>({3, 4}, {7, 9, 4, 2, 3, 2, 11, 5, 1, 6, 7, 8});
  std::vector<int> assignment;
  const double total = linearAssignment(cost, assignment, 4.5);
  std::vector<double> results{double(count), change, double(status), double(failure), double(empty.empty()), total};
  results.insert(results.end(), assignment.begin(), assignment.end());
  numbers(f, "math/solvers", results);
}

}  // namespace

void linearAlgebra(Fixtures &f) {
  systems(f);
  components(f);
  solvers(f);
}

}  // namespace generated
