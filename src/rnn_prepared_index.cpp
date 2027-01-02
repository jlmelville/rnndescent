//  rnndescent -- An R package for nearest neighbor descent
//
//  Copyright (C) 2026 James Melville
//  This file is part of rnndescent and is distributed under the terms of the
//  GNU General Public License, version 3 or later.

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Rcpp.h>

#include "rnn_compact.h"
#include "rnn_distance.h"
#include "rnn_prepared_index.h"
#include "rnn_rptree_from_r.h"
#include "rnn_util.h"
#include "tdoann/distance.h"
#include "tdoann/distancebase.h"

using Rcpp::IntegerVector;
using Rcpp::List;
using Rcpp::LogicalMatrix;
using Rcpp::NumericMatrix;
using Rcpp::NumericVector;

namespace {
// The weak references permit collection of handles and let the unload hook
// run their finalizers before the native library is unmapped.
std::unordered_map<SEXP, SEXP> prepared_index_refs;

template <typename Index> void finalize_prepared_index(SEXP handle) {
  delete static_cast<Index *>(R_ExternalPtrAddr(handle));
  R_ClearExternalPtr(handle);
  prepared_index_refs.erase(handle);
}

template <typename Index>
SEXP register_prepared_index(std::unique_ptr<Index> index, SEXP tag) {
  Rcpp::XPtr<Index> handle(nullptr, false, tag);
  const auto registration =
      prepared_index_refs.emplace(handle, R_NilValue).first;
  try {
    registration->second = Rcpp::unwindProtect([&] {
      return R_MakeWeakRefC(handle, R_NilValue, finalize_prepared_index<Index>,
                            TRUE);
    });
  } catch (...) {
    prepared_index_refs.erase(registration);
    throw;
  }
  R_SetExternalPtrAddr(handle, index.release());
  return handle;
}

auto prepared_search_graph(const List &graph, std::size_t n_reference)
    -> rnndescent::PreparedDenseIndex::Graph {
  auto row_ptr = Rcpp::as<std::vector<std::size_t>>(graph["row_ptr"]);
  auto col_idx = Rcpp::as<std::vector<RNN_DEFAULT_IDX>>(graph["col_idx"]);
  const NumericVector distances = graph["dist"];
  // SparseAdjacency validates the compressed arrays. Prepared graphs also
  // require a complete set of reference IDs, without missing entries.
  using Graph = rnndescent::PreparedDenseIndex::Graph;
  if (row_ptr.size() != n_reference + 1 ||
      static_cast<std::size_t>(distances.size()) != col_idx.size() ||
      std::find(col_idx.begin(), col_idx.end(), Graph::npos()) !=
          col_idx.end()) {
    Rcpp::stop("Invalid prepared search graph");
  }
  return {std::move(row_ptr), std::move(col_idx)};
}

auto prepare_sparse_search_forest(const List &forest, int n_reference, int ndim)
    -> rnndescent::PreparedSparseIndex::Forest {
  using Index = rnndescent::PreparedSparseIndex;
  const std::string margin = forest["margin"];
  if (margin == "implicit") {
    return r_to_search_forest_implicit<Index::Idx>(forest, n_reference);
  }
  return r_to_sparse_search_forest<Index::In, Index::Idx>(forest, n_reference,
                                                          ndim);
}
} // namespace

// [[Rcpp::export(rng = false)]]
void rnn_release_prepared_indexes() {
  while (!prepared_index_refs.empty()) {
    R_RunWeakRefFinalizer(prepared_index_refs.begin()->second);
  }
}

// [[Rcpp::export(rng = false)]]
SEXP rnn_prepare_dense_index(const NumericMatrix &reference, const List &graph,
                             const List &forest, const std::string &metric,
                             bool compact = false) {
  using Index = rnndescent::PreparedDenseIndex;
  if (reference.nrow() == 0 || reference.ncol() == 0) {
    Rcpp::stop("Expected a nonempty dense numeric reference");
  }
  auto [calculate, preprocess] =
      get_dense_distance_funcs<Index::In, Index::Out>(metric);
  const auto ndim = static_cast<std::size_t>(reference.nrow());
  using Codes = rnndescent::compact::Codes;
  if (compact && ndim > Codes::max_features) {
    Rcpp::stop("Compact cosine search supports at most " +
               std::to_string(Codes::max_features) + " features");
  }
  validate_haversine_ndim(ndim, metric);
  auto search_forest =
      r_to_search_forest<Index::In, Index::Idx>(forest, reference.ncol(), ndim);
  auto search_graph = prepared_search_graph(graph, reference.ncol());
  auto data = is_probability_metric(metric)
                  ? r_to_vec_for_probability<Index::In>(reference, metric,
                                                        "reference", true)
                  : copy_finite_reference<Index::In>(reference);
  validate_haversine_radians(data, ndim, metric);
  if (preprocess) {
    preprocess(data, ndim);
  } else if (metric == "spearmanr") {
    rnndescent::rank_dense_observations(data, ndim);
    calculate = tdoann::correlation<Index::Out, tdoann::DataIt<Index::In>>;
  }
  std::unique_ptr<Codes> compact_reference;
  if (compact) {
    compact_reference =
        std::make_unique<Codes>(data.cbegin(), search_graph.n_points, ndim);
  }
  auto index = std::make_unique<Index>(
      Index{std::move(data), std::move(search_graph), std::move(search_forest),
            ndim, metric, calculate, preprocess, std::move(compact_reference)});
  return register_prepared_index(std::move(index),
                                 rnndescent::prepared_index_tag());
}

// [[Rcpp::export(rng = false)]]
SEXP rnn_prepare_logical_index(const LogicalMatrix &reference,
                               const List &graph, const List &forest,
                               const std::string &metric) {
  using Index = rnndescent::PreparedLogicalIndex;
  if (reference.nrow() == 0 || reference.ncol() == 0) {
    Rcpp::stop("Expected a nonempty dense logical reference");
  }
  const auto calculate =
      find_packed_distance_func<Index::Out, Index::Idx>(metric);
  if (!calculate) {
    Rcpp::stop(
        "rnnd_prepare() requires a packed metric for dense logical indexes");
  }
  auto search_graph = prepared_search_graph(graph, reference.ncol());
  auto search_forest =
      r_to_search_forest_implicit<Index::Idx>(forest, reference.ncol());
  auto index = std::make_unique<Index>(
      Index{pack_logical_matrix(reference), std::move(search_graph),
            std::move(search_forest),
            static_cast<std::size_t>(reference.nrow()), calculate});
  return register_prepared_index(std::move(index),
                                 rnndescent::prepared_logical_index_tag());
}

// [[Rcpp::export(rng = false)]]
SEXP rnn_prepare_sparse_index(const IntegerVector &ind,
                              const IntegerVector &ptr,
                              const NumericVector &data, int ndim,
                              const List &graph, const List &forest,
                              const std::string &metric) {
  using Index = rnndescent::PreparedSparseIndex;
  if (ndim <= 0 || ptr.size() < 2 ||
      ptr.size() - 1 > std::numeric_limits<int>::max()) {
    Rcpp::stop("Expected a nonempty sparse reference");
  }
  rnndescent::check_sparse_storage(ind, ptr, data.size(), ndim);
  const int n_reference = ptr.size() - 1;
  auto search_graph = prepared_search_graph(graph, n_reference);
  auto search_forest = prepare_sparse_search_forest(forest, n_reference, ndim);
  auto reference = create_sparse_self_distance_impl<Index::Distance>(
      ind, ptr, data, ndim, metric);
  auto index = std::make_unique<Index>(
      Index{std::move(reference), std::move(search_graph),
            std::move(search_forest), static_cast<std::size_t>(ndim), metric,
            get_sparse_distance_funcs<Index::In, Index::Out>(metric).first});
  return register_prepared_index(std::move(index),
                                 rnndescent::prepared_sparse_index_tag());
}
