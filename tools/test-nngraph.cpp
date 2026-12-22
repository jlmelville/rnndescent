// Raw-vector empty construction is latent behind guarded public R paths.
#include "tdoann/bvset.h"
#include "tdoann/nngraph.h"
#include "tdoann/randnbrs.h"
#include "tdoann/search.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

void empty_copy() {
  const std::vector<uint32_t> idx;
  const std::vector<float> dist;
  const tdoann::NNGraph<float> graph(idx, dist, 0);
  assert(graph.n_points == 0 && graph.n_nbrs == 0);
  assert(graph.idx.empty() && graph.dist.empty());
}

void empty_move() {
  std::vector<uint32_t> idx;
  std::vector<float> dist;
  const tdoann::NNGraph<float> graph(std::move(idx), std::move(dist), 0);
  assert(graph.n_points == 0 && graph.n_nbrs == 0);
  assert(graph.idx.empty() && graph.dist.empty());
}

void zero_width_heap() {
  tdoann::NNHeap<float> heap(3, 0);
  assert(heap.n_points == 3 && heap.n_nbrs == 0 && heap.n_nbrs1 == 0);
  assert(heap.idx.empty() && heap.dist.empty());
  heap.deheap_sort();
  heap.deheap_sort(0);
  assert(heap.idx.empty() && heap.dist.empty());
}

void visited_bounds() {
  auto visited = tdoann::create_set(3);
  tdoann::mark_visited(visited, 2);
  assert(tdoann::has_been_and_mark_visited(visited, 2, 3));
  // The fourth bit fits the block, but is outside the graph.
  bool rejected = false;
  try {
    tdoann::has_been_and_mark_visited(visited, 3, 3);
  } catch (const std::out_of_range &) {
    rejected = true;
  }
  assert(rejected);
  assert(!tdoann::has_been_and_mark_visited(visited, 3));
}

void serial_interrupts() {
  constexpr uint32_t rows = 301;
  const tdoann::SerialExecutor executor;
  struct Cancel : tdoann::ProgressBase {
    bool check_interrupt() override { return true; }
  } cancel;

  // Use a counter as the random stream. Its key must still be the final row.
  auto fill = [&](tdoann::ProgressBase &progress) {
    uint32_t filled = 0;
    tdoann::fill_random_rows(
        rows, 0, progress, executor,
        [&](std::size_t end) {
          assert(end == rows && filled == 0);
          return &filled;
        },
        [](uint32_t &next, uint32_t row) {
          assert(next == row);
          ++next;
        });
    return filled;
  };
  tdoann::NullProgress uninterrupted;
  assert(fill(uninterrupted) == rows);
  const auto partial = fill(cancel);
  assert(partial > 0 && partial < rows);

  // With no edges, each visited query replaces its count sentinel with zero.
  struct Distance : tdoann::BaseDistance<float> {
    std::size_t get_nx() const override { return 1; }
    std::size_t get_ny() const override { return rows; }
    float calculate(const uint32_t &, const uint32_t &) const override {
      return 0;
    }
  } distance;
  const tdoann::SparseAdjacency<> graph({0, 0}, {});
  tdoann::NNHeap<float> heap(rows, 1);
  std::vector<std::size_t> counts(rows, 1);
  tdoann::nn_query(graph, heap, distance, 0, 0, counts, 0, cancel, executor);
  assert(counts.front() == 0 && counts.back() == 1);
}

void controls() {
  const std::vector<uint32_t> idx{1, 0, 0, 1};
  const std::vector<float> dist{0.5f, 0, 0.5f, 0};
  const tdoann::NNGraph<float> copied(idx, dist, 2);
  auto move_idx = idx;
  auto move_dist = dist;
  const tdoann::NNGraph<float> moved(std::move(move_idx), std::move(move_dist),
                                     2);
  for (const auto *graph : {&copied, &moved}) {
    assert(graph->n_points == 2 && graph->n_nbrs == 2);
    assert(graph->idx == idx && graph->dist == dist);
  }
  const tdoann::NNGraph<float> shaped(0, 7);
  assert(shaped.n_points == 0 && shaped.n_nbrs == 7);
  assert(shaped.idx.empty() && shaped.dist.empty());
  tdoann::NNHeap<float> empty_heap(0, 7);
  const auto converted = tdoann::heap_to_graph(std::move(empty_heap));
  assert(converted.n_points == 0 && converted.n_nbrs == 7);
  assert(converted.idx.empty() && converted.dist.empty());
}

int main(int argc, char **argv) {
  const std::string mode = argc > 1 ? argv[1] : "all";
  if (mode == "all" || mode == "copy") {
    empty_copy();
  }
  if (mode == "all" || mode == "move") {
    empty_move();
  }
  if (mode == "all" || mode == "zero-width") {
    zero_width_heap();
  }
  if (mode == "all" || mode == "controls") {
    visited_bounds();
    serial_interrupts();
    controls();
  }
  std::cout << "nngraph construction: PASS (" << mode << ")\n";
}
