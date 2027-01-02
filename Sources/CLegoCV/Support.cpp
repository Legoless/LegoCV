#include "Internal.hpp"

namespace {

struct LastError {
  std::string name, message, function;
  bool lost = false;  // Memory ran out while the details were being stored.
};
thread_local LastError lastError;

lcv_status store(lcv_status status, const char *name, const char *message, const char *function) noexcept {
  try {
    lastError.name = name;
    lastError.message = message;
    lastError.function = function;
    lastError.lost = false;
  } catch (...) {
    lastError.lost = true;
  }
  return status;
}

}  // namespace

namespace lcv {

lcv_status recordCurrentException() noexcept {
  try {
    throw;
  } catch (const cv::Exception &e) {
    // 0 means success here, so a code of 0 becomes OpenCV's "Unspecified error".
    const lcv_status status = e.code == cv::Error::StsOk ? cv::Error::StsError : e.code;
    return store(status, e.codeMessage(), e.err.c_str(), e.func.c_str());
  } catch (const std::bad_alloc &e) {
    return store(cv::Error::StsNoMem, "Insufficient memory", e.what(), "");
  } catch (const std::exception &e) {
    return store(LCV_STATUS_CXX_EXCEPTION, "C++ exception", e.what(), "");
  } catch (...) {
    return store(LCV_STATUS_CXX_EXCEPTION, "C++ exception", "Unknown exception type", "");
  }
}

void fail(cv::Error::Code code, const std::string &message, const char *function) {
  throw cv::Exception(code, message, function, "", 0);
}

}  // namespace lcv

const char *lcv_last_error_name(void) noexcept {
  return lastError.lost ? "Insufficient memory" : lastError.name.c_str();
}
const char *lcv_last_error_message(void) noexcept {
  return lastError.lost ? "Memory ran out while reporting an error" : lastError.message.c_str();
}
const char *lcv_last_error_function(void) noexcept { return lastError.lost ? "" : lastError.function.c_str(); }

lcv_status lcv_fail_int32(int64_t value) noexcept {
  return lcv::guard([&] {
    lcv::fail(cv::Error::StsOutOfRange, std::to_string(value) + " does not fit in a 32-bit integer", "");
  });
}

thread_local int64_t lcv::balance = 0;

void lcv_free(void *pointer) noexcept {
  if (pointer) --lcv::balance;
  std::free(pointer);
}

int64_t lcv_balance(void) noexcept { return lcv::balance; }
