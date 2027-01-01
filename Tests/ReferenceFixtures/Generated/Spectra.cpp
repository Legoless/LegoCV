#include "Bindings.hpp"

namespace generated {

void spectra(Fixtures &f) {
  using namespace cv;
  Mat signal(4, 6, CV_64F), divisor(4, 6, CV_64FC2);
  for (int i = 0; i < 24; ++i) {
    signal.ptr<double>()[i] = (i * 13 + 5) % 29 - 8;
    divisor.ptr<Vec2d>()[i] = Vec2d(i + 1, (i % 5) - 2);
  }
  f.write("core/signal", signal);
  f.write("core/divisorSpectrum", divisor);
  Mat complex(signal.size(), CV_64FC2, Scalar()), out, cosine;
  dft(signal, complex, DFT_ROWS | DFT_COMPLEX_OUTPUT, 2);
  f.write("core/fourierRows", complex);
  idft(complex, out, DFT_ROWS | DFT_SCALE | DFT_REAL_OUTPUT, 2);
  f.write("core/inverseRows", out);
  mulSpectrums(complex, divisor, out, DFT_ROWS, true);
  f.write("core/spectrumProduct", out);
  divSpectrums(complex, divisor, out, DFT_ROWS, false);
  f.write("core/spectrumRatio", out);
  dct(signal, cosine);
  f.write("core/cosine", cosine);
  idct(cosine, out);
  f.write("core/inverseCosine", out);
  numbers(f, "math/optimalSize", {double(getOptimalDFTSize(67)), double(getOptimalDFTSize(127))});

  const auto saved = theRNG().state;
  Mat bytes(3, 5, CV_8UC3), values(2, 7, CV_32FC2);
  setRNGSeed(345);
  randu(bytes, Scalar(1, 23, 90), Scalar(17, 47, 134));
  f.write("core/uniformBytes", bytes);
  const Mat low = Mat_<double>({1, 2}, {-2.5, 5.25}), high = Mat_<double>({1, 2}, {2.75, 12.75});
  setRNGSeed(-191);
  randu(values, low, high);
  f.write("core/uniformValues", values);
  setRNGSeed(921);
  randn(values, Scalar(0.75, 12), Scalar(1.25, 3.5));
  f.write("core/normal", values);
  const Mat covariance = Mat_<double>({2, 2}, {3, 0.25, -0.5, 2});
  setRNGSeed(1893);
  randn(values, low, covariance);
  f.write("core/normalMatrix", values);
  setRNGSeed(729);
  randShuffle(bytes, 2.25);
  f.write("core/shuffled", bytes);
  theRNG().state = saved;
}

}  // namespace generated
