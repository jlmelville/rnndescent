// BSD 2-Clause License
//
// Copyright 2021 James Melville
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#ifndef TDOANN_PREPARE_H
#define TDOANN_PREPARE_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <type_traits>
#include <vector>

#include "distancebase.h"
#include "nngraph.h"
#include "parallel.h"
#include "random.h"

namespace tdoann {

constexpr std::size_t diversification_rows_per_worker = 100;

// Returns a vector of indices that represents the sorted order of elements in
// the range [first, last).
template <typename It>
auto order(It first, It last) -> std::vector<std::size_t> {
  std::vector<std::size_t> idx(last - first);
  std::iota(idx.begin(), idx.end(), static_cast<std::size_t>(0));

  auto cmp = [&first](std::size_t diff_a, std::size_t diff_b) -> bool {
    return *(first + diff_a) < *(first + diff_b);
  };
  std::stable_sort(idx.begin(), idx.end(), cmp);

  return idx;
}

template <typename Out, typename Idx>
void degree_prune_impl(const SparseNNGraph<Out, Idx> &graph,
                       SparseNNGraph<Out, Idx> &result, std::size_t max_degree,
                       std::size_t begin, std::size_t end) {
  for (std::size_t i = begin; i < end; i++) {
    const auto unpruned_n_nbrs = graph.n_nbrs(i);
    if (unpruned_n_nbrs <= max_degree) {
      continue;
    }

    std::vector<std::size_t> ordered(unpruned_n_nbrs);
    std::iota(ordered.begin(), ordered.end(), static_cast<std::size_t>(0));
    auto cmp = [&](std::size_t a, std::size_t b) {
      const auto dist_a = graph.distance(i, a);
      const auto dist_b = graph.distance(i, b);
      return dist_a < dist_b ||
             (dist_a == dist_b && graph.index(i, a) < graph.index(i, b));
    };
    std::nth_element(ordered.begin(), ordered.begin() + max_degree,
                     ordered.end(), cmp);
    for (std::size_t j = max_degree; j < unpruned_n_nbrs; j++) {
      result.mark_for_deletion(i, ordered[j]);
    }
  }
}

template <typename Out, typename Idx>
auto degree_prune(const SparseNNGraph<Out, Idx> &graph, std::size_t max_degree,
                  std::size_t n_threads, ProgressBase &progress,
                  const Executor &executor) -> SparseNNGraph<Out, Idx> {
  SparseNNGraph<Out, Idx> result(graph.row_ptr, graph.col_idx, graph.dist);
  auto worker = [&](std::size_t begin, std::size_t end) {
    degree_prune_impl(graph, result, max_degree, begin, end);
  };
  ExecutionParams exec_params{n_threads == 0 ? diversification_rows_per_worker
                                             : 0};
  dispatch_work(worker, graph.n_points, n_threads, exec_params, progress,
                executor);
  return result;
}

// remove neighbors which are "occlusions"
// for point i with neighbors p and q, if d(p, q) < d(i, p), then p occludes q
template <typename Out, typename Idx, typename Stop = std::nullptr_t,
          typename CalculateFour = std::nullptr_t>
void remove_long_edges_impl(const SparseNNGraph<Out, Idx> &graph,
                            const BaseDistance<Out, Idx> &distance,
                            RandomGenerator &rand, double prune_probability,
                            SparseNNGraph<Out, Idx> &result, std::size_t begin,
                            std::size_t end, const Stop &stop = nullptr,
                            const CalculateFour &calculate_four = nullptr) {
  static constexpr auto zero = Out{0};
  for (std::size_t i = begin; i < end; i++) {
    if constexpr (!std::is_same_v<Stop, std::nullptr_t>) {
      if (stop()) {
        return;
      }
    }
    const std::size_t n_nbrs = graph.n_nbrs(i);
    if (n_nbrs == 0) {
      continue;
    }
    std::vector<uint8_t> retained(n_nbrs, 1);

    const std::size_t row_ptr_i = graph.row_ptr[i];

    // order neighbors by increasing distance
    std::vector<std::size_t> ordered =
        order(graph.dist.begin() + row_ptr_i,
              graph.dist.begin() + graph.row_ptr[i + 1]);
    // loop starts at 1: we always keep the nearest neighbor so we start with
    // the next nearest neighbor
    for (std::size_t j = 1; j < n_nbrs; j++) {
      if constexpr (!std::is_same_v<Stop, std::nullptr_t>) {
        if (stop()) {
          return;
        }
      }
      const std::size_t jth_nearest = ordered[j];
      const std::size_t ijn = row_ptr_i + jth_nearest;
      Idx nbr_j = graph.col_idx[ijn];
      Out dist_ij = graph.dist[ijn];

      const auto prunes = [&](Out dist_jk) {
        const auto draw = rand.unif();
        return dist_jk < dist_ij && draw < prune_probability;
      };
      if constexpr (!std::is_same_v<CalculateFour, std::nullptr_t>) {
        std::array<Idx, 4> targets;
        std::size_t filled = 0;
        bool pruned = false;
        for (std::size_t k = 0; k < j; ++k) {
          const auto kth_nearest = ordered[k];
          if (!retained[kth_nearest]) {
            continue;
          }
          targets[filled++] = graph.col_idx[row_ptr_i + kth_nearest];
          if (filled == targets.size()) {
            const auto values = calculate_four(nbr_j, targets);
            // Apply comparisons and draw in scalar order up to the first prune.
            for (const auto value : values) {
              if (prunes(value)) {
                pruned = true;
                break;
              }
            }
            filled = 0;
            if (pruned) {
              break;
            }
          }
        }
        if (!pruned) {
          for (std::size_t lane = 0; lane < filled; ++lane) {
            if (prunes(distance.calculate(nbr_j, targets[lane]))) {
              pruned = true;
              break;
            }
          }
        }
        retained[jth_nearest] = !pruned;
      } else {
        // check the distance between j and all retained neighbors (k) so far
        for (std::size_t k = 0; k < j; k++) {
          const std::size_t kth_nearest = ordered[k];
          if (!retained[kth_nearest]) {
            // k was already considered an occlusion, no need to test
            continue;
          }
          Idx nbr_k = graph.col_idx[row_ptr_i + kth_nearest];
          if (prunes(distance.calculate(nbr_j, nbr_k))) {
            // j occludes k, mark j for deletion
            retained[jth_nearest] = 0;
            break;
          }
        }
      }
    }

    const std::size_t result_row_ptr_i = result.row_ptr[i];
    for (std::size_t j = 0; j < n_nbrs; j++) {
      const std::size_t jth_nearest = ordered[j];
      if (!retained[jth_nearest]) {
        result.dist[result_row_ptr_i + jth_nearest] = zero;
      }
    }
  }
}

template <typename Out, typename Idx, typename Stop = std::nullptr_t>
auto remove_long_edges(const SparseNNGraph<Out, Idx> &graph,
                       const BaseDistance<Out, Idx> &distance,
                       RandomGenerator &rand, double prune_probability,
                       const Stop &stop = nullptr) -> SparseNNGraph<Out, Idx> {
  SparseNNGraph<Out, Idx> result(graph.row_ptr, graph.col_idx, graph.dist);
  remove_long_edges_impl(graph, distance, rand, prune_probability, result, 0,
                         graph.n_points, stop);
  return result;
}

template <typename Out, typename Idx, typename CalculateFour = std::nullptr_t>
auto remove_long_edges(const SparseNNGraph<Out, Idx> &graph,
                       const BaseDistance<Out, Idx> &distance,
                       ParallelRandomProvider &parallel_rand,
                       double prune_probability, std::size_t n_threads,
                       ProgressBase &progress, const Executor &executor,
                       const CalculateFour &calculate_four = nullptr)
    -> SparseNNGraph<Out, Idx> {
  SparseNNGraph<Out, Idx> result(graph.row_ptr, graph.col_idx, graph.dist);
  parallel_rand.initialize();
  auto worker = [&](std::size_t begin, std::size_t end) {
    auto rand = parallel_rand.get_parallel_instance(end);
    remove_long_edges_impl(graph, distance, *rand, prune_probability, result,
                           begin, end, nullptr, calculate_four);
  };
  ExecutionParams exec_params{diversification_rows_per_worker * n_threads};
  dispatch_work(worker, graph.n_points, n_threads, exec_params, progress,
                executor);
  return result;
}

template <typename Out, typename Idx>
auto merge_graphs(const SparseNNGraph<Out, Idx> &graph1,
                  const SparseNNGraph<Out, Idx> &graph2)
    -> SparseNNGraph<Out, Idx> {
  const std::size_t n_points = graph1.n_points;

  std::vector<std::size_t> merged_row_ptr(n_points + 1, 0);
  std::vector<Idx> merged_col_idx;
  std::vector<Out> merged_dist;

  for (std::size_t i = 0; i < n_points; i++) {
    const auto begin1 = graph1.row_ptr[i];
    const auto end1 = graph1.row_ptr[i + 1];
    const auto begin2 = graph2.row_ptr[i];
    const auto end2 = graph2.row_ptr[i + 1];

    // Insert neighbors from graph1
    merged_col_idx.insert(merged_col_idx.end(), graph1.col_idx.begin() + begin1,
                          graph1.col_idx.begin() + end1);
    merged_dist.insert(merged_dist.end(), graph1.dist.begin() + begin1,
                       graph1.dist.begin() + end1);

    // Insert neighbors from graph2 only if they're not already present in
    // graph1
    for (auto j = begin2; j < end2; j++) {
      if (!std::binary_search(graph1.col_idx.begin() + begin1,
                              graph1.col_idx.begin() + end1,
                              graph2.col_idx[j])) {
        merged_col_idx.push_back(graph2.col_idx[j]);
        merged_dist.push_back(graph2.dist[j]);
      }
    }

    // Update the merged_row_ptr for the next iteration
    merged_row_ptr[i + 1] = merged_col_idx.size();
  }
  return SparseNNGraph<Out, Idx>(merged_row_ptr, merged_col_idx, merged_dist);
}

} // namespace tdoann
#endif // TDOANN_PREPARE_H
