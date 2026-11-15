#ifndef RMS_TILE_PLAN_H
#define RMS_TILE_PLAN_H

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

namespace rms {

struct TilePlan {
  int64_t rowsPerTile;
  uint64_t scratchBytes;
};

// The software scratchpad holds residual f32 values. Inputs, the final
// output, and scalar loop state are outside this budget.
inline std::optional<TilePlan> planTile(int64_t rows, int64_t width,
                                        uint64_t budget) {
  constexpr uint64_t bytesPerElement = 4;
  budget = std::min(budget, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
  if (rows <= 0 || width <= 0 ||
      static_cast<uint64_t>(width) > budget / bytesPerElement)
    return std::nullopt;

  uint64_t rowBytes = static_cast<uint64_t>(width) * bytesPerElement;
  uint64_t tileRows = std::min(static_cast<uint64_t>(rows), budget / rowBytes);
  return TilePlan{static_cast<int64_t>(tileRows), tileRows * rowBytes};
}

} // namespace rms

#endif
