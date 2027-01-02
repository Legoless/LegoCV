#include "Media.hpp"

#include <opencv2/core/async.hpp>
#include <opencv2/core/bindings_utils.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/core/parallel/parallel_backend.hpp>

namespace generated {
namespace {

void environment(Fixtures &f) {
  using namespace cv;
  // Only store portable properties, never the build log, hardware description or local paths.
  const auto version = getVersionString();
  const auto features = getCPUFeaturesLine();
  const int threads = getNumThreads();
  const bool optimized = useOptimized();
  setNumThreads(0);
  setUseOptimized(false);
  const bool result = parallel::setParallelForBackend("unknown-test-backend", false);
  numbers(f, "runtime/settings", {double(threads > 0), double(getNumThreads()), double(useOptimized()),
                                   double(checkHardwareSupport(CV_CPU_SSE2)), double(result)});
  setUseOptimized(optimized);
  setNumThreads(threads);
  const int thread = getThreadNum();
  numbers(f, "runtime/build", {double(getVersionMajor()), double(getVersionMinor()), double(getVersionRevision()),
                                double(getBuildInformation().find(version) != std::string::npos),
                                double(getNumberOfCPUs() > 0), double(features == getCPUFeaturesLine()),
                                double(thread == getThreadNum())});
  text(f, "runtime/feature", getHardwareFeatureName(CV_CPU_SSE2));
  ipp::setUseIPP(true);
  ipp::setUseIPP_NotExact(true);
  ocl::setUseOpenCL(true);
  ocl::finish();
  numbers(f, "runtime/backends", {double(ipp::useIPP()), double(ipp::useIPP_NotExact()), double(ocl::haveOpenCL()),
                                   double(ocl::useOpenCL()), double(ocl::haveAmdBlas()), double(ocl::haveAmdFft())});
  text(f, "runtime/ipp", ipp::getIppVersion());

  MediaDirectory folder;
  const std::string file = "sample-lookup.txt", absent = "missing-sample-lookup.txt";
  std::ofstream(folder.file(file)) << "data";
  samples::addSamplesDataSearchPath(folder.file(""));
  samples::addSamplesDataSearchSubDirectory("extra");
  const auto cache = utils::fs::getCacheDirectoryForDownloads();
  numbers(f, "runtime/paths", {double(samples::findFile(file, true, true) == folder.file(file)),
                               double(samples::findFile(absent, false, true).empty()),
                               double(samples::findFileOrKeep(absent, true) == absent),
                               double(cache == "disabled" || std::filesystem::is_directory(cache))});
}

void timing(Fixtures &f) {
  using namespace cv;
  TickMeter meter;
  const auto start = getTickCount();
  const double frequency = getTickFrequency();
  for (int i = 0; i < 2; ++i) {
    meter.start();
    const auto now = getTickCount();
    while (getTickCount() == now) {}
    meter.stop();
  }
  std::vector<double> results{
      double(getTickCount() > start), double(getCPUTickCount() != 0), double(frequency > 0),
      double(meter.getCounter()), double(meter.getTimeTicks() > meter.getLastTimeTicks()),
      double(meter.getLastTimeTicks() > 0), double(meter.getTimeSec() == meter.getTimeTicks() / frequency),
      double(meter.getTimeMilli() == meter.getTimeSec() * 1e3), double(meter.getTimeMicro() == meter.getTimeMilli() * 1e3),
      double(meter.getLastTimeSec() == meter.getLastTimeTicks() / frequency),
      double(meter.getLastTimeMilli() == meter.getLastTimeSec() * 1e3),
      double(meter.getLastTimeMicro() == meter.getLastTimeMilli() * 1e3),
      double(meter.getFPS() == meter.getCounter() / meter.getTimeSec()),
      double(meter.getAvgTimeSec() == meter.getTimeSec() / meter.getCounter()),
      double(meter.getAvgTimeMilli() == meter.getAvgTimeSec() * 1e3)};
  meter.reset();
  results.insert(results.end(), {double(meter.getCounter()), double(meter.getTimeTicks()),
                                 double(meter.getLastTimeTicks()), meter.getFPS(), meter.getAvgTimeSec()});
  numbers(f, "runtime/clock", results);

  auto pending = utils::testAsyncArray(f.scene(Rect(2, 4, 5, 3)));
  Mat output;
  const bool ready = pending.wait_for(0.);
  const bool fetched = pending.get(output, 1000000.);
  f.write("core/asyncTimed", output);
  const bool after = pending.valid();
  pending.release();
  numbers(f, "runtime/async", {double(ready), double(fetched), double(after), double(pending.valid())});
}

void deviceProperties(Fixtures &f) {
  using Device = cv::ocl::Device;
  const auto &device = Device::getDefault();
  std::vector<double> results{double(device.localMemType())};
  // Every device query except localMemType() throws in the OpenCL-free builds.
  auto query = [&](auto method, auto... args) {
    try {
      (device.*method)(args...);
      results.push_back(0);
    } catch (const cv::Exception &error) {
      results.push_back(error.code);
    }
  };
  query(&Device::name);
  query(&Device::extensions);
  query(&Device::isExtensionSupported, "cl_khr_fp64");
  query(&Device::version);
  query(&Device::vendorName);
  query(&Device::OpenCL_C_Version);
  query(&Device::OpenCLVersion);
  query(&Device::deviceVersionMajor);
  query(&Device::deviceVersionMinor);
  query(&Device::driverVersion);
  query(&Device::type);
  query(&Device::addressBits);
  query(&Device::available);
  query(&Device::compilerAvailable);
  query(&Device::linkerAvailable);
  query(&Device::doubleFPConfig);
  query(&Device::singleFPConfig);
  query(&Device::halfFPConfig);
  query(&Device::hasFP64);
  query(&Device::hasFP16);
  query(&Device::endianLittle);
  query(&Device::errorCorrectionSupport);
  query(&Device::executionCapabilities);
  query(&Device::globalMemCacheSize);
  query(&Device::globalMemCacheType);
  query(&Device::globalMemCacheLineSize);
  query(&Device::globalMemSize);
  query(&Device::localMemSize);
  query(&Device::hostUnifiedMemory);
  query(&Device::imageSupport);
  query(&Device::imageFromBufferSupport);
  query(&Device::intelSubgroupsSupport);
  query(&Device::image2DMaxWidth);
  query(&Device::image2DMaxHeight);
  query(&Device::image3DMaxWidth);
  query(&Device::image3DMaxHeight);
  query(&Device::image3DMaxDepth);
  query(&Device::imageMaxBufferSize);
  query(&Device::imageMaxArraySize);
  query(&Device::vendorID);
  query(&Device::isAMD);
  query(&Device::isIntel);
  query(&Device::isNVidia);
  query(&Device::maxClockFrequency);
  query(&Device::maxComputeUnits);
  query(&Device::maxConstantArgs);
  query(&Device::maxConstantBufferSize);
  query(&Device::maxMemAllocSize);
  query(&Device::maxParameterSize);
  query(&Device::maxReadImageArgs);
  query(&Device::maxWriteImageArgs);
  query(&Device::maxSamplers);
  query(&Device::maxWorkGroupSize);
  query(&Device::maxWorkItemDims);
  query(&Device::memBaseAddrAlign);
  query(&Device::nativeVectorWidthChar);
  query(&Device::nativeVectorWidthShort);
  query(&Device::nativeVectorWidthInt);
  query(&Device::nativeVectorWidthLong);
  query(&Device::nativeVectorWidthFloat);
  query(&Device::nativeVectorWidthDouble);
  query(&Device::nativeVectorWidthHalf);
  query(&Device::preferredVectorWidthChar);
  query(&Device::preferredVectorWidthShort);
  query(&Device::preferredVectorWidthInt);
  query(&Device::preferredVectorWidthLong);
  query(&Device::preferredVectorWidthFloat);
  query(&Device::preferredVectorWidthDouble);
  query(&Device::preferredVectorWidthHalf);
  query(&Device::printfBufferSize);
  query(&Device::profilingTimerResolution);
  numbers(f, "runtime/device", results);
}

}  // namespace

void runtime(Fixtures &f) {
  environment(f);
  timing(f);
  deviceProperties(f);
}

}  // namespace generated
