#include "lcv_runtime.hpp"
#include <atomic>

namespace {
std::atomic<int64_t> liveObjects{0};
}
lcv::Counted::Counted() noexcept { ++liveObjects; }
lcv::Counted::~Counted() { --liveObjects; }

int64_t lcv_live_objects(void) noexcept { return liveObjects; }
bool lcv_mat_is_shared(const lcv_mat *m) noexcept { return !m->m.empty() && (!m->m.u || m->m.u->refcount > 1); }

void lcv_free(void *memory) noexcept { std::free(memory); }
lcv_status lcv_make_type(int32_t depth, int32_t channels, int32_t *type) noexcept {
    return lcv::guard([&] {
        CV_CheckGE(depth, 0, "");
        CV_CheckLT(depth, static_cast<int32_t>(CV_DEPTH_MAX), "");
        CV_CheckGE(channels, 1, "");
        CV_CheckLE(channels, static_cast<int32_t>(CV_CN_MAX), "");
        *type = CV_MAKETYPE(depth, channels);
    });
}
