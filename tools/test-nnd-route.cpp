#include "pforr.h"
#include "rnn_nnd_route.h"
#include "tdoann/nndcommon.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
constexpr uint32_t n_points = 103;

class TestExecutor : public tdoann::Executor {
public:
  mutable std::atomic<std::size_t> dispatched_workers{0};

  void parallel_for(std::size_t begin, std::size_t end,
                    std::function<void(std::size_t, std::size_t)> worker,
                    std::size_t n_threads,
                    std::size_t grain_size) const override {
    dispatched_workers = 0;
    auto counted = [&](std::size_t first, std::size_t last) {
      ++dispatched_workers;
      worker(first, last);
    };
    pforr::parallel_for(begin, end, counted, n_threads, grain_size);
  }
};

void check_edge_cache_row_offset() {
  // All IDs fit in a byte, but the last row starts at slot 256.
  tdoann::NNDHeap<float, uint8_t> heap(33, 8);
  for (std::size_t i = 0; i < heap.idx.size(); ++i) {
    heap.idx[i] = static_cast<uint8_t>(i % heap.n_nbrs);
  }
  heap.idx.back() = 31;
  const auto cache = tdoann::EdgeCache<uint8_t>::from_graph(heap);
  assert(cache.contains(31, 32));
  assert(!cache.contains(7, 32));
}

void check_join_windows(const TestExecutor &executor) {
  using Join = tdoann::ParallelLocalJoin<float, uint32_t>;
  constexpr uint32_t width = Join::window_size;
  constexpr uint32_t rows = 2 * width + 3;
  struct Distance : tdoann::BaseDistance<float> {
    std::size_t get_nx() const override { return rows; }
    std::size_t get_ny() const override { return rows; }
    float calculate(const uint32_t &p, const uint32_t &q) const override {
      return p == q ? 0.0F : 1.0F;
    }
  } distance;
  tdoann::NNHeap<float> fresh(rows, 2), old(rows, 2);
  // Pivots on either side of each window propose tied and repeated pairs.
  for (uint32_t row :
       {0U, width - 1, width, 2 * width - 1, 2 * width, rows - 1}) {
    const auto slot = std::size_t{2} * row;
    fresh.idx[slot] = row;
    fresh.idx[slot + 1] = 1;
    old.idx[slot] = 1;
    old.idx[slot + 1] = 2;
  }
  tdoann::NNDProgress progress(std::make_unique<tdoann::NullProgress>());
  auto compare = [&](auto &whole, auto &windowed) {
    tdoann::NNDHeap<float> reference(rows, 3);
    auto actual = reference;
    for (int round = 0; round < 2; ++round) {
      std::size_t expected = 0;
      for (std::size_t begin = 0; begin < rows; begin += Join::window_size) {
        whole.execute(reference, fresh, old, fresh.n_nbrs, begin,
                      std::min<std::size_t>(rows, begin + Join::window_size));
        expected += whole.apply(reference);
      }
      const auto count =
          windowed.execute(actual, fresh, old, progress, 4, executor);
      assert(count == expected);
      assert(actual.idx == reference.idx && actual.dist == reference.dist &&
             actual.flags == reference.flags);
    }
  };
  tdoann::LowMemParallelLocalJoin<float, uint32_t> low(distance),
      low_ref(distance);
  compare(low_ref, low);
  tdoann::NNDHeap<float> empty(rows, 3);
  tdoann::CacheParallelLocalJoin<float, uint32_t> cached(empty, distance),
      cached_ref(empty, distance);
  compare(cached_ref, cached);
}
} // namespace

int main() {
  // Check allocation arithmetic without reserving any candidate storage.
  tdoann::check_candidate_width<float, uint32_t>(1000000, 80);
  bool rejected = false;
  try {
    tdoann::check_candidate_width<float, uint32_t>(
        std::vector<float>().max_size() / 2 + 1, 2);
  } catch (const std::length_error &) {
    rejected = true;
  }
  assert(rejected);

  const TestExecutor executor;
  check_edge_cache_row_offset();
  check_join_windows(executor);
  rnndescent::RowUpdateQueues<float, uint32_t> queues;
  using Edge = tdoann::ParallelLocalJoin<float, uint32_t>::Update;
  std::array<std::vector<Edge>, n_points> edges;
  tdoann::NNDHeap<float> serial(n_points, 2);
  for (uint32_t i = 0; i < n_points; ++i) {
    serial.checked_push(i, 0.0F, i);
    serial.checked_push(i, 10.0F, (i + 1) % n_points);
  }
  std::fill(serial.flags.begin(), serial.flags.end(), 0);
  auto routed = serial;

  // These ties compete for one slot on row 11 from different source ranges.
  edges[0] = {{1, 11, 3.0F}, {1, 11, 3.0F}};
  edges[2] = {{11, 2, 3.0F}, {11, 11, 1.0F}};
  edges[4] = {{4, 5, 9.0F}, {4, 8, 10.0F}};
  edges[8] = {{11, 3, 2.0F}, {3, 2, 3.0F}};
  edges[10] = {{8, 4, 4.0F}, {2, 1, 0.5F}};
  edges[15] = {{5, 11, 1.0F}};

  // The middle window uses more scoring workers than heap owners. Two
  // distant sources propose tied neighbors to the same destination.
  edges[36] = {{70, 6, 2.0F}};
  edges[87] = {{9, 70, 2.0F}};
  edges[102] = {{3, 8, 1.0F}};
  constexpr std::size_t workers = 48;
  const std::array<std::pair<std::size_t, std::size_t>, 3> batches{
      {{0, 8}, {8, 102}, {102, 103}}};
  for (const auto &[begin, end] : batches) {
    std::size_t expected = 0;
    for (auto row = begin; row < end; ++row) {
      for (const auto &[p, q, weight] : edges[row]) {
        expected += serial.checked_push_pair(p, weight, q);
      }
    }
    queues.collect(routed, begin, end, workers, executor,
                   [&](auto from, auto to, auto emit) {
                     for (auto row = from; row < to; ++row) {
                       for (const auto &[p, q, weight] : edges[row]) {
                         emit(p, q, weight);
                       }
                     }
                   });
    assert(executor.dispatched_workers == std::min(end - begin, workers));
    const auto count = queues.apply(routed, executor);
    assert(count == expected);
    assert(routed.idx == serial.idx && routed.dist == serial.dist &&
           routed.flags == serial.flags);
    if (begin == 0) {
      assert(routed.contains(11, 1) && !routed.contains(11, 2));
    }
  }
  assert(routed.contains(70, 6) && !routed.contains(70, 9));
  std::cout << "destination routing: PASS (ordered heaps across batches)\n";
}
