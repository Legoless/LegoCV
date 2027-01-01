#pragma once

#include "Bindings.hpp"

namespace generated {

void stitching(Fixtures &f);

inline void media(Fixtures &f) {
  stitching(f);
}

}  // namespace generated
