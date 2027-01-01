#include "rnn_leaf_coverage.h"
#include "rnn_parallel.h"
#include "tdoann/rptree.h"

#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <vector>

// Enumerate bounded draws so the pivot test is independent of the RNG.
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

void check_pivots() {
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

namespace {
using Heap = tdoann::NNHeap<float, uint32_t>;

struct TiedDistance : tdoann::BaseDistance<float> {
  mutable std::atomic<std::size_t> scores{0};
  float calculate(const uint32_t &p, const uint32_t &q) const override {
    ++scores;
    return p == q ? 0.0f : static_cast<float>(1 + (p + q) % 3);
  }
  std::size_t get_nx() const override { return 12; }
  std::size_t get_ny() const override { return 12; }
};

// Count all pairs before filtering, even those rejected by both heaps.
struct CheckBatch : tdoann::ProgressBase {
  const TiedDistance &distance;
  std::size_t limit, previous = 0;
  bool interrupt = false;

  CheckBatch(const TiedDistance &d, std::size_t limit)
      : distance(d), limit(limit) {}
  bool check_interrupt() override {
    const auto now = distance.scores.load();
    assert(now - previous <= limit);
    previous = now;
    return interrupt;
  }
};

template <std::size_t Limit, typename CalculateFour>
void check_leaf_batches(const CalculateFour &four, const TiedDistance &distance,
                        bool self, std::size_t threads) {
  const auto x = Heap::npos();
  const std::vector<uint32_t> leaves{8, 0, 9,  2, 5, 4, 1,  11, 3,  6, 10, 7,
                                     6, 3, 10, 5, 4, x, x,  x,  x,  x, x,  x,
                                     1, 9, 8,  3, 5, 0, 10, 7,  11, 6, 4,  2};
  RParallelExecutor executor;
  tdoann::NullProgress silent;
  // Score all leaves together, then force smaller windows on the same inputs.
  distance.scores = 0;
  const auto expected = tdoann::init_rp_tree(distance, leaves, 12, 4, self, 0,
                                             silent, executor, four);
  const auto pairs = distance.scores.exchange(0);
  assert(pairs == (self ? 171u : 142u));
  CheckBatch progress(distance, Limit);
  Heap actual(12, 4);
  tdoann::detail::init_rp_tree_bounded<Limit>(
      distance, actual, leaves, 12, self, threads, progress, executor, four);
  assert(progress.previous == pairs && distance.scores == pairs);
  assert(actual.idx == expected.idx && actual.dist == expected.dist);

  if constexpr (Limit == 8) {
    // Interrupt after scoring the first piece, before applying any offers.
    progress.interrupt = true;
    Heap stopped(12, 4);
    const auto empty = stopped.idx;
    tdoann::detail::init_rp_tree_bounded<Limit>(
        distance, stopped, leaves, 12, self, threads, progress, executor, four);
    assert(distance.scores == pairs + Limit && stopped.idx == empty);
  }
}

void check_leaf_labels() {
  using rnndescent::LeafCoverage;
  std::vector<uint32_t> leaves(65536);
  std::iota(leaves.begin(), leaves.end(), 0u);
  assert(LeafCoverage::from_leaves(leaves, 1, leaves.size(), 1));
  leaves.push_back(65536);
  assert(!LeafCoverage::from_leaves(leaves, 1, leaves.size(), 1));
  // Labels restart for every tree, so the forest can exceed 65,536 leaves.
  constexpr std::size_t per_tree = 32769;
  leaves.resize(2 * per_tree);
  std::iota(leaves.begin() + per_tree, leaves.end(), 0u);
  assert(LeafCoverage::from_leaves(leaves, 1, per_tree, 2));
}
} // namespace

int main() {
  check_pivots();
  check_leaf_labels();
  for (auto threads : {0u, 1u, 4u}) {
    for (bool self : {false, true}) {
      TiedDistance d;
      // Make an accidental shift between four-way and scalar scoring visible.
      auto four = [&](uint32_t p, const std::array<uint32_t, 4> &q) {
        std::array<float, 4> result;
        for (std::size_t i = 0; i < q.size(); ++i)
          result[i] = d.calculate(p, q[i]) + 0.125f;
        return result;
      };
      check_leaf_batches<96>(nullptr, d, self, threads);
      check_leaf_batches<96>(four, d, self, threads);
      check_leaf_batches<8>(nullptr, d, self, threads);
      check_leaf_batches<8>(four, d, self, threads);
    }
  }
}
