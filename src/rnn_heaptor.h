//  rnndescent -- An R package for nearest neighbor descent
//
//  Copyright (C) 2019 James Melville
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

#ifndef RNN_HEAPTOR_H
#define RNN_HEAPTOR_H

#include <cstddef>

#include <Rcpp.h>

#include "tdoann/heap.h"
#include "tdoann/parallel.h"
#include "tdoann/progressbase.h"

#include "rnn_parallel.h"

// input heap index is 0-indexed
// output idx R matrix is 1-indexed and untransposed
template <typename NbrHeap>
auto heap_indices_to_r(const NbrHeap &heap,
                       Rcpp::NumericMatrix *nn_dist = nullptr,
                       bool unzero = true) -> Rcpp::IntegerMatrix {
  Rcpp::IntegerMatrix nn_idx(heap.n_points, heap.n_nbrs);
  std::size_t n_points = heap.n_points;
  std::size_t n_nbrs = heap.n_nbrs;
  int unz = unzero ? 1 : 0;
  constexpr auto missing = static_cast<typename NbrHeap::Index>(-1);
  for (std::size_t i = 0; i < n_points; i++) {
    std::size_t innbrs = i * n_nbrs;
    for (std::size_t j = 0; j < n_nbrs; j++) {
      std::size_t innbrsj = innbrs + j;
      if (nn_dist) {
        (*nn_dist)(i, j) =
            heap.idx[innbrsj] == missing ? NA_REAL : heap.dist[innbrsj];
      }
      nn_idx(i, j) = heap.idx[innbrsj] + unz;
    }
  }
  return nn_idx;
}

template <typename NbrHeap>
auto sorted_heap_to_r(const NbrHeap &heap, bool unzero = true) -> Rcpp::List {
  int n_points = heap.n_points;
  int n_nbrs = heap.n_nbrs;

  Rcpp::NumericMatrix nn_dist(n_points, n_nbrs);
  auto nn_idx = heap_indices_to_r(heap, &nn_dist, unzero);

  return Rcpp::List::create(Rcpp::Named("idx") = nn_idx,
                            Rcpp::Named("dist") = nn_dist);
}

// input heap index is 0-indexed
// output idx R matrix is 1-indexed and untransposed
//  (or 0-indexed if unzero=false)
template <typename NbrHeap>
auto heap_to_r(NbrHeap &heap, std::size_t n_threads,
               tdoann::ProgressBase &progress, const tdoann::Executor &executor,
               bool unzero = true) -> Rcpp::List {
  tdoann::sort_heap(heap, n_threads, progress, executor);
  return sorted_heap_to_r(heap, unzero);
}

template <typename NbrHeap>
auto heap_to_r(NbrHeap &heap, bool unzero = true) -> Rcpp::List {
  constexpr std::size_t n_threads = 0;
  RParallelExecutor executor;
  tdoann::NullProgress progress;
  tdoann::sort_heap(heap, n_threads, progress, executor);
  return sorted_heap_to_r(heap, unzero);
}

#endif // RNN_HEAPTOR_H
