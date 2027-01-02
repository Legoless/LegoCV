#include "Bindings.hpp"

namespace generated {

void tensors(Fixtures &f) {
  using namespace cv;
  const int shape[] = {2, 3, 4};
  Mat a(3, shape, CV_32S), out;
  for (int i = 0; i < 24; ++i) a.ptr<int>()[i] = i;
  transpose(a, std::vector<int>{1, 2, 0}, out);
  f.write("core/permuted", out);
  flipND(a, out, 1);
  f.write("core/flipND", out);
  Mat withOnes;
  unsqueeze(a, withOnes, {1, 4});
  f.write("core/unsqueezed", withOnes);
  squeeze(withOnes, out, {1});
  f.write("core/squeezed", out);
  flatten(a, out, 1, -1);
  f.write("core/flat", out);
  reshape(a, out, {0, 2, -1});
  f.write("core/reshaped", out);
  slice(a, {1, 0, 3}, {-1, 3, -1}, {-1, 2, -2}, out);
  f.write("core/strided", out);
  repeat(a, std::vector<int>{2, 1, 3}, out);
  f.write("core/tiledND", out);
  std::vector<Mat> parts;
  split(a, 1, {1, 2}, parts);
  f.write("core/firstPart", parts[0]);
  f.write("core/lastPart", parts[1]);
  concat(std::vector<Mat>{parts[1], parts[0]}, 1, out);
  f.write("core/lastFirst", out);
  const Mat row = Mat_<short>({1, 3}, {2, 7, 5});
  const Mat target = Mat_<int>({3, 1}, {2, 4, 3});
  broadcast(row, target, out);
  f.write("core/broadcast", out);
  int unused = 0;
  Mat scalar(0, &unused, CV_16S);
  *scalar.ptr<short>() = -23;
  broadcast(scalar, MatShape::scalar(), out);
  f.write("core/broadcastScalar", out);
  broadcast(scalar, std::vector<int>{2, 0, 3}, out);
  f.write("core/broadcastEmpty", out);

  const Mat b = Mat_<float>({3, 4}, {8, -2, 7, -2, 9, 3, 4, 5, 9, -1, 7, 2});
  reduceArgMin(b, out, 1, true);
  f.write("core/argMin", out);
  reduceArgMax(b, out, 0);
  f.write("core/argMax", out);
  Mat values;
  a.convertTo(values, CV_32F);
  reduce(values, out, ReduceParams(REDUCE_SUM, {0, -1}, false, CV_64F));
  f.write("core/reducedND", out);
  const Mat c = Mat_<float>({3, 4}, {2, -1, 4, 1, 3, 8, 11, 0, -6, 2, 4, 8});
  std::vector<Mat> expressions;
  texpr("({0} - 2*{1}, {1} + {0}*{0})", std::vector<Mat>{b, c}, expressions);
  f.write("core/linearExpression", expressions.at(0));
  f.write("core/quadraticExpression", expressions.at(1));

  const Mat patch = f.scene(Rect(6, 3, 5, 2)), second = f.scene(Rect(15, 7, 5, 2));
  transpose(patch, out);
  f.write("core/transposed", out);
  flip(patch, out, 0);
  f.write("core/flipped", out);
  repeat(patch, 3, 2, out);
  f.write("core/tiled", out);
  hconcat(std::vector<Mat>{patch, second}, out);
  f.write("core/joinedCols", out);
  vconcat(std::vector<Mat>{second, patch}, out);
  f.write("core/joinedRows", out);

  MatShape original({2, 5, 3, 4});
  original.layout = DATA_LAYOUT_NCHW;
  const auto blocked = original.toLayout(DATA_LAYOUT_BLOCK, 4);
  const auto expanded = MatShape({1, 3, 1}).expand(MatShape({2, 1, 4}));
  const auto inferred = original.reshape(MatShape({0, 3, -1}));
  numbers(f, "math/shapes", {double(original.channels()), double(blocked.channels()), double(blocked.C),
                              double(expanded[0]), double(expanded[1]), double(expanded[2]), double(inferred[0]),
                              double(inferred[1]), double(inferred[2]), double(MatShape::scalar().isScalar())});
}

}  // namespace generated
