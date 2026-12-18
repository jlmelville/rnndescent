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

#ifndef RNN_UTIL_H
#define RNN_UTIL_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

#include <Rcpp.h>

#include "tdoann/nngraph.h"

using RNN_DEFAULT_IN = float;
using RNN_DEFAULT_DIST = float;
using RNN_DEFAULT_IDX = uint32_t;

#define RNND_MAX_IDX (std::numeric_limits<int>::max)()

std::string timestamp(bool print_date = false);
void print_time(bool print_date = false);
std::ostream &tsmessage();
void ts(const std::string &);
void zero_index(Rcpp::IntegerMatrix &, int max_idx = RNND_MAX_IDX,
                bool missing_ok = false);

namespace rnndescent {
// Check the offsets and feature bounds before using them to traverse storage.
inline void check_sparse_storage(const Rcpp::IntegerVector &ind,
                                 const Rcpp::IntegerVector &ptr,
                                 R_xlen_t data_size, std::size_t n_features) {
  if (ptr.size() == 0 || ptr[0] != 0 || ptr[ptr.size() - 1] != data_size ||
      ind.size() != data_size || !std::is_sorted(ptr.begin(), ptr.end()) ||
      std::any_of(ind.begin(), ind.end(), [n_features](int i) {
        return i < 0 || static_cast<std::size_t>(i) >= n_features;
      })) {
    Rcpp::stop("Invalid sparse storage for search");
  }
}
} // namespace rnndescent

// by default we do NOT unzero unlike heap_to_r
template <typename Out, typename Idx>
auto graph_to_r(const tdoann::NNGraph<Out, Idx> &graph, bool unzero = false)
    -> Rcpp::List {
  Rcpp::IntegerMatrix indices(graph.n_points, graph.n_nbrs);
  Rcpp::NumericMatrix dist(graph.n_points, graph.n_nbrs);
  const int unz = unzero ? 1 : 0;
  constexpr auto missing = tdoann::NNGraph<Out, Idx>::npos();

  for (std::size_t i = 0; i < graph.n_points; ++i) {
    const auto row_offset = i * graph.n_nbrs;
    for (std::size_t j = 0; j < graph.n_nbrs; ++j) {
      const auto idx_ij = row_offset + j;
      if (graph.idx[idx_ij] == missing) {
        indices(i, j) = unzero ? 0 : -1;
        dist(i, j) = NA_REAL;
        continue;
      }
      indices(i, j) = static_cast<int>(graph.idx[idx_ij]) + unz;
      dist(i, j) = graph.dist[idx_ij];
    }
  }

  return Rcpp::List::create(Rcpp::_("idx") = indices, Rcpp::_("dist") = dist);
}

template <typename T>
auto r_to_vec(const Rcpp::IntegerVector &data) -> std::vector<T> {
  return Rcpp::as<std::vector<T>>(data);
}

template <typename T>
auto r_to_vec(const Rcpp::NumericVector &data) -> std::vector<T> {
  return Rcpp::as<std::vector<T>>(data);
}

template <typename T>
auto r_to_vec(const Rcpp::NumericMatrix &data) -> std::vector<T> {
  return Rcpp::as<std::vector<T>>(data);
}

template <typename T>
auto r_to_vec(const Rcpp::LogicalMatrix &data) -> std::vector<T> {
  std::vector<T> vec;
  vec.reserve(data.size());

  for (int j = 0; j < data.ncol(); ++j) {
    for (int i = 0; i < data.nrow(); ++i) {
      const auto value = data(i, j);
      if (value == NA_LOGICAL) {
        Rcpp::stop("Logical feature values must not be NA");
      }
      vec.push_back(static_cast<T>(value));
    }
  }

  return vec;
}

template <typename T>
auto r_to_vect(const Rcpp::NumericMatrix &data) -> std::vector<T> {
  return Rcpp::as<std::vector<T>>(Rcpp::transpose(data));
}

template <typename Int>
inline auto r_to_idx(const Rcpp::IntegerMatrix &nn_idx,
                     int max_idx = RNND_MAX_IDX) -> std::vector<Int> {
  Rcpp::IntegerMatrix nn_idx_copy = Rcpp::clone(nn_idx);
  constexpr bool missing_ok = true;
  zero_index(nn_idx_copy, max_idx, missing_ok);

  // don't use Rcpp::as because we may need to static cast missing value -1 to
  // the equivalent unsigned (very large) value
  std::vector<Int> idx_vec;
  idx_vec.reserve(nn_idx_copy.size());
  for (int i = 0; i < nn_idx_copy.ncol(); ++i) {
    for (int j = 0; j < nn_idx_copy.nrow(); ++j) {
      idx_vec.push_back(static_cast<Int>(nn_idx_copy(j, i)));
    }
  }
  return idx_vec;
}

// this assumes the input is already zero-indexed
template <typename Int>
inline auto r0_to_idx(const Rcpp::IntegerVector &nn_idx) -> std::vector<Int> {
  std::vector<Int> idx_vec;
  idx_vec.reserve(nn_idx.size());
  for (int i = 0; i < nn_idx.size(); ++i) {
    idx_vec.push_back(static_cast<Int>(nn_idx(i)));
  }
  return idx_vec;
}

template <typename Int>
inline auto r_to_idxt(const Rcpp::IntegerMatrix &nn_idx,
                      int max_idx = RNND_MAX_IDX) -> std::vector<Int> {
  auto nn_idx_copy = Rcpp::clone(nn_idx);
  constexpr bool missing_ok = true;
  zero_index(nn_idx_copy, max_idx, missing_ok);
  nn_idx_copy = Rcpp::transpose(nn_idx_copy);

  std::vector<Int> idx_vec;
  idx_vec.reserve(nn_idx_copy.size());
  for (int i = 0; i < nn_idx_copy.ncol(); ++i) {
    for (int j = 0; j < nn_idx_copy.nrow(); ++j) {
      idx_vec.push_back(static_cast<Int>(nn_idx_copy(j, i)));
    }
  }
  return idx_vec;
}

template <typename Out = RNN_DEFAULT_DIST, typename Idx = RNN_DEFAULT_IDX>
auto r_to_sparse_graph(const Rcpp::IntegerMatrix &idx,
                       const Rcpp::NumericMatrix &dist)
    -> tdoann::SparseNNGraph<Out, Idx> {

  auto idx_vec = r_to_idxt<Idx>(idx);
  auto dist_vec = r_to_vect<Out>(dist);

  const std::size_t nrow = idx.nrow();
  std::vector<std::size_t> ptr(nrow + 1);
  const std::size_t ncol = idx.ncol();
  for (std::size_t i = 0; i < nrow + 1; i++) {
    ptr[i] = i * ncol;
  }

  return tdoann::SparseNNGraph<Out, Idx>(ptr, idx_vec, dist_vec);
}

template <typename Out = RNN_DEFAULT_DIST, typename Idx = RNN_DEFAULT_IDX>
auto r_to_sparse_graph(const Rcpp::List &reference_graph)
    -> tdoann::SparseNNGraph<Out, Idx> {
  return tdoann::SparseNNGraph<Out, Idx>(reference_graph["row_ptr"],
                                         reference_graph["col_idx"],
                                         reference_graph["dist"]);
}

template <typename SparseNNGraph>
auto sparse_graph_to_r(const SparseNNGraph &sparse_graph) -> Rcpp::List {
  return Rcpp::List::create(Rcpp::_("row_ptr") = sparse_graph.row_ptr,
                            Rcpp::_("col_idx") = sparse_graph.col_idx,
                            Rcpp::_("dist") = sparse_graph.dist);
}

#endif // RNN_UTIL_H
