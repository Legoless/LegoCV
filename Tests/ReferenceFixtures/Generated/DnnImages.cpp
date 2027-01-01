#include "Dnn.hpp"

#include <opencv2/imgproc.hpp>

namespace generated {
namespace {

using namespace cv;
using namespace cv::dnn;

void images(Fixtures &f) {
  const Mat a = f.scene(Rect(5, 3, 7, 3)), b = f.scene(Rect(32, 24, 7, 3));
  const std::vector<Mat> pair{b, a};
  f.write("dnn/a", a);
  f.write("dnn/b", b);
  f.write("dnn/default", blobFromImage(a));
  f.write("dnn/crop", blobFromImage(a, 0.25, {5, 6}, Scalar(1, 7, 13), true, true, CV_32F, INTER_NEAREST));
  f.write("dnn/bytes", blobFromImages(pair, 1, {4, 5}, Scalar(), true, false, CV_8U, INTER_NEAREST));
  const Mat batch = blobFromImages(pair);
  f.write("dnn/batch", batch);
  std::vector<Mat> planes;
  imagesFromBlob(batch, planes);
  CV_Assert(planes.size() == 2);
  f.write("dnn/plane0", planes[0]);
  f.write("dnn/plane1", planes[1]);

  Image2BlobParams defaults;
  numbers(f, "dnn/defaultParams", {defaults.scalefactor[0], defaults.scalefactor[1], defaults.scalefactor[2],
                                  defaults.scalefactor[3], double(defaults.size.width), double(defaults.size.height),
                                  defaults.mean[0], defaults.mean[1], defaults.mean[2], defaults.mean[3],
                                  double(defaults.swapRB), double(defaults.ddepth == CV_32F),
                                  double(defaults.datalayout), double(defaults.paddingmode), defaults.borderValue[0],
                                  defaults.borderValue[1], defaults.borderValue[2], defaults.borderValue[3],
                                  double(defaults.interpolation)});
  CV_Assert(norm(blobFromImageWithParams(a), blobFromImage(a)) == 0);
  CV_Assert(norm(blobFromImagesWithParams(pair, defaults), batch) == 0);
  Image2BlobParams padding(Scalar(0.5, 2, 4), {6, 6}, Scalar(3, 1, 5), true, CV_32F, DNN_LAYOUT_NHWC,
                           DNN_PMODE_LETTERBOX, Scalar(31, 17, 7), INTER_NEAREST);
  Mat single, multiple;
  blobFromImageWithParams(a, single, padding);
  blobFromImagesWithParams(pair, multiple, padding);
  f.write("dnn/letterbox", single);
  f.write("dnn/letterboxes", multiple);
  const std::vector<Rect> boxes{{2, 2, 3, 1}, {1, 3, 4, 2}};
  const Size original(35, 15);
  std::vector<Rect> mapped;
  padding.blobRectsToImageRects(boxes, mapped, original);
  mapped.push_back(padding.blobRectToImageRect({3, 2, 1, 2}, original));
  padding.paddingmode = DNN_PMODE_CROP_CENTER;
  // Choose y = 3. At y = 2 a fused multiply-add can change the truncated
  // coordinate from 4 to 5 when the 0.4f scale is promoted to double.
  mapped.push_back(padding.blobRectToImageRect(boxes[1], original));
  mapped.push_back(defaults.blobRectToImageRect(boxes[1], original));
  f.write("dnn/mapped", Mat(mapped, true));

  const Mat pixels = Mat_<Vec3f>({1, 2}, {Vec3f(1, 2, 3), Vec3f(10, 20, 30)});
  const Image2BlobParams nhwc(Scalar(0.5, 2, 4), {}, Scalar(3, 1, 5), true, CV_32F, DNN_LAYOUT_NHWC);
  // This OpenCV path writes into the input. Supply a separate copy per image.
  f.write("dnn/nhwc", blobFromImageWithParams(pixels.clone(), nhwc));
  f.write("dnn/repeated", blobFromImagesWithParams(std::vector<Mat>{pixels.clone(), pixels.clone()}, nhwc));
}

void inputDepths(Fixtures &f) {
  Mat parent(2, 6, CV_8UC3);
  for (int i = 0; i < 36; ++i) parent.ptr<uchar>()[i] = uchar(i + 1);
  const Rect left(1, 0, 4, 2), right(2, 0, 4, 2);
  const Image2BlobParams scaled(Scalar::all(0.5), {}, Scalar(2, 4, 6), true);
  const Image2BlobParams bytes(Scalar::all(1), {}, {}, false, CV_8U);
  const auto single = blobFromImage(parent(left));
  const auto batch = blobFromImages(std::vector<Mat>{parent(left), parent(right)});
  const auto normalized = blobFromImageWithParams(parent(left), scaled);
  const auto normalizedBatch = blobFromImagesWithParams(std::vector<Mat>{parent(left), parent(right)}, scaled);
  const auto byteImage = blobFromImageWithParams(parent(left), bytes);
  const auto byteBatch = blobFromImagesWithParams(std::vector<Mat>{parent(left), parent(right)}, bytes);
  // All these integer samples are exactly representable at every supported depth.
  // Padded rows use OpenCV's numeric conversion. Its arm64 packed CV_32SC3
  // path instead interprets groups of four pixels as Float bit patterns.
  for (int depth : {CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F}) {
    Mat source;
    parent.convertTo(source, depth);
    const Mat image = source(left);
    const std::vector<Mat> pair{image, source(right)};
    CV_Assert(!image.isContinuous());
    CV_Assert(norm(blobFromImage(image), single) == 0 && norm(blobFromImages(pair), batch) == 0);
    CV_Assert(norm(blobFromImageWithParams(image, scaled), normalized) == 0);
    CV_Assert(norm(blobFromImagesWithParams(pair, scaled), normalizedBatch) == 0);
    CV_Assert(norm(blobFromImageWithParams(image, bytes), byteImage) == 0);
    CV_Assert(norm(blobFromImagesWithParams(pair, bytes), byteBatch) == 0);
  }
  f.write("dnn/nchw", single);
  f.write("dnn/nchwBatch", batch);
  f.write("dnn/nchwScaled", normalized);
  f.write("dnn/nchwScaledBatch", normalizedBatch);
  f.write("dnn/nchwBytes", byteImage);
  f.write("dnn/nchwByteBatch", byteBatch);
  f.write("dnn/nchwResized", blobFromImage(parent(left), 1, {2, 2}, {}, false, false, CV_32F, INTER_NEAREST));

  auto nhwc = scaled;
  nhwc.datalayout = DNN_LAYOUT_NHWC;
  f.write("dnn/interleaved", blobFromImageWithParams(parent(left), nhwc));
  f.write("dnn/interleavedBatch", blobFromImagesWithParams(std::vector<Mat>{parent(left), parent(right)}, nhwc));
}

void suppression(Fixtures &f) {
  const std::vector<Rect2d> boxes{{1.5, 2, 9, 6}, {2.25, 2, 9, 6}, {5, 2, 9, 6},
                                  {21, 8, 4, 3}, {40, 4, 8, 8}, {12, 16, 5, 3}};
  const std::vector<float> scores{0.8f, 0.95f, 0.7f, 0.3f, 0.2f, 0.27f};
  const std::vector<int> classes{1, 2, 2, 1, 2, 3};
  std::vector<int> indices;
  auto save = [&](const String &name) { f.write("dnn/" + name, Mat(indices, true)); };
  NMSBoxes(boxes, scores, 0.25f, 0.6f, indices);
  save("nms");
  NMSBoxes(boxes, scores, 0.25f, 0.6f, indices, 0.6f, 4);
  save("adaptive");
  NMSBoxesBatched(boxes, scores, classes, 0.25f, 0.6f, indices, 0.6f, 4);
  save("classes");

  const std::vector<RotatedRect> rotated{{{3, 4}, {8, 2}, 10}, {{3, 4}, {8, 2}, 98},
                                         {{4, 4}, {8, 2}, 12}, {{30, 7}, {4, 5}, -35}};
  NMSBoxes(rotated, {0.72f, 0.91f, 0.84f, 0.33f}, 0.3f, 0.4f, indices);
  save("rotated");

  // Overlap of the first pair is 0.6. Decaying 0.75 to 0.45 suppresses
  // the second box. Limiting the input to three candidates drops the fourth.
  const std::vector<RotatedRect> nearby{{{7, 6}, {8, 4}, 0}, {{9, 6}, {8, 4}, 0},
                                        {{24, 9}, {4, 6}, 20}, {{40, 4}, {5, 8}, -30}};
  NMSBoxes(nearby, {0.95f, 0.85f, 0.82f, 0.77f}, 0.3f, 0.75f, indices, 0.6f, 3);
  save("rotatedAdaptive");

  const std::vector<Rect> rounded{{1, 2, 9, 6}, {2, 2, 9, 6}, {5, 2, 9, 6},
                                 {21, 8, 4, 3}, {40, 4, 8, 8}, {12, 16, 5, 3}};
  std::vector<float> updated;
  softNMSBoxes(rounded, scores, updated, 0.1f, 0.4f, indices);
  save("gaussian");
  f.write("dnn/gaussianScores", Mat(updated, true));
  softNMSBoxes(rounded, scores, updated, 0.1f, 0.4f, indices, 4, 0.75f, SoftNMSMethod::SOFTNMS_LINEAR);
  save("linear");
  f.write("dnn/linearScores", Mat(updated, true));
  numbers(f, "dnn/badBoxes", {dnnError([&] { NMSBoxes(boxes, {0.5f}, 0.3f, 0.5f, indices); })});
}

}  // namespace

void dnnImages(Fixtures &f) {
  images(f);
  inputDepths(f);
  suppression(f);
}

}  // namespace generated
