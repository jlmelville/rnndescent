//  rnndescent -- An R package for nearest neighbor descent
//
//  Copyright (C) 2023 James Melville
//
//  This file is part of rnndescent
//
//  rnndescent is free software: you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation, either version 3 of the License, or
//  (at your option) any later version.
//
//  rnndescent is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with rnndescent.  If not, see <http://www.gnu.org/licenses/>.

#ifndef RNN_INIT_H
#define RNN_INIT_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include <Rcpp.h>

#include "tdoann/distancebase.h"
#include "tdoann/heap.h"
#include "tdoann/randnbrs.h"

#include "rnndescent/random.h"

#include "rnn_distance_batch.h"
#include "rnn_leaf_coverage.h"
#include "rnn_parallel.h"
#include "rnn_progress.h"
#include "rnn_util.h"

// Continue a dense graph with the feature storage already owned by the tree
// scorer.
Rcpp::List refine_dense_tree(
    const tdoann::VectorDistance<float, RNN_DEFAULT_DIST, RNN_DEFAULT_IDX>
        &distance,
    std::size_t ndim, const Rcpp::List &seed, const std::string &metric,
    const Rcpp::List &controls, std::size_t n_threads, bool verbose,
    const rnndescent::DenseDistanceFour<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX>
        *cosine = nullptr,
    const rnndescent::LeafCoverage *coverage = nullptr);

// Build the directed initial heap and optionally serialize the implicit forest.
tdoann::NNHeap<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX> implicit_leaf_heap(
    const tdoann::BaseDistance<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX> &distance,
    std::size_t ndim, uint32_t nnbrs, const std::string &metric,
    uint32_t n_trees, uint32_t leaf_size, uint32_t max_tree_depth,
    bool include_self, std::size_t n_threads, bool verbose, Rcpp::List *forest);

enum class RandomFill { permutation, shuffle_prefix, sample_k };

// fill up heap, replacing any "missing" data with randomly chosen neighbors
template <typename NbrHeap>
void fill_random(NbrHeap &current_graph,
                 const tdoann::BaseDistance<typename NbrHeap::DistanceOut,
                                            typename NbrHeap::Index> &distance,
                 std::size_t n_threads, bool verbose,
                 RandomFill fill = RandomFill::permutation) {

  const auto end = current_graph.idx.end();
  if (std::find(current_graph.idx.begin(), end, NbrHeap::npos()) == end) {
    // no missing data, nothing to do
    return;
  }

  if (verbose) {
    tsmessage()
        << "Graph contains missing data: filling with random neighbors\n";
  }

  using Idx = typename NbrHeap::Index;
  rnndescent::ParallelIntRNGAdapter<Idx, rnndescent::DQIntSampler> rng_provider;
  RParallelExecutor executor;
  RPProgress fill_progress(false);
  if (fill == RandomFill::shuffle_prefix) {
    const Idx n_ref_points = distance.get_nx();
    rng_provider.initialize();
    tdoann::fill_random_row_ranges(
        current_graph.n_points, n_threads, fill_progress, executor,
        [&](std::size_t end) { return rng_provider.get_instance(end); },
        [&](auto &rng, Idx query, std::size_t end) {
          if (current_graph.is_full(query)) {
            return;
          }
          const auto insert = [&](Idx ref) {
            current_graph.checked_push(query, distance.calculate(ref, query),
                                       ref);
            return !current_graph.is_full(query);
          };
          // Full rows consume no draws. Only a later incomplete row in this
          // worker's range needs the stream advanced past the whole shuffle.
          auto next = static_cast<std::size_t>(query) + 1;
          while (next < end && current_graph.is_full(static_cast<Idx>(next))) {
            ++next;
          }
          if (next == end) {
            rng.visit_final_shuffle_prefix(n_ref_points, insert);
          } else {
            rng.visit_shuffle_prefix(n_ref_points, insert);
          }
        });
  } else {
    tdoann::fill_random(current_graph, distance, rng_provider, n_threads,
                        fill_progress, executor, fill == RandomFill::sample_k);
  }
  if (verbose) {
    tsmessage() << "Finished random fill\n";
  }
}

#endif // RNN_INIT_H
