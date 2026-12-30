// Enumerate bounded draws so the pivot test is independent of the RNG.
#include "tdoann/rptree.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <vector>

struct PivotDraws : tdoann::RandomIntGenerator<uint32_t> {
  uint32_t size;
  std::array<uint32_t, 2> draws;
  uint32_t used = 0;

  PivotDraws(uint32_t n, uint32_t first, uint32_t second)
      : size(n), draws{first, second} {}

  uint32_t rand_int(uint32_t bound) override {
    assert(used < draws.size() && bound == size - used);
    return draws[used++];
  }

  std::vector<uint32_t> sample(int, int) override {
    assert(false);
    return {};
  }
};

int main() {
  for (uint32_t n = 2; n <= 8; ++n) {
    const std::vector<uint32_t> indices(n);
    for (uint32_t first = 0; first < n; ++first) {
      std::vector<uint32_t> counts(n);
      for (uint32_t second = 0; second < n - 1; ++second) {
        PivotDraws rng(n, first, second);
        const auto [left, right] = tdoann::select_random_points(indices, rng);
        assert(rng.used == 2 && left == first && right < n);
        // Preserve the seeded choice whenever the original draws are distinct.
        assert(first == second || right == second);
        ++counts[right];
      }
      for (uint32_t i = 0; i < n; ++i) {
        assert(counts[i] == (i == first ? 0u : 1u));
      }
    }
  }
}
