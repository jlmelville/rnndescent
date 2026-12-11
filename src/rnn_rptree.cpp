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

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>
#include <type_traits>
#include <utility>

#include <Rcpp.h>

#include "rnndescent/random.h"
#include "tdoann/rptree.h"
#include "tdoann/rptreeimplicit.h"
#include "tdoann/rptreesparse.h"

#include "rnn_distance.h"
#include "rnn_distance_batch.h"
#include "rnn_distance_cosine.h"
#include "rnn_distance_normalized.h"
#include "rnn_heaptor.h"
#include "rnn_hub_tree.h"
#include "rnn_init.h"
#include "rnn_parallel.h"
#include "rnn_progress.h"
#include "rnn_rptree_angular.h"
#include "rnn_rptree_from_r.h"
#include "rnn_rptree_shared.h"
#include "rnn_util.h"

using Rcpp::_;
using Rcpp::IntegerMatrix;
using Rcpp::IntegerVector;
using Rcpp::List;
using Rcpp::LogicalMatrix;
using Rcpp::NumericMatrix;
using Rcpp::NumericVector;

// needed for RP Tree calculations
// https://github.com/lmcinnes/pynndescent/blob/db258cea34cce7e11e90a460c1f8a0bd8b69f1c1/pynndescent/pynndescent_.py#L764
// angular metrics currently are:
// "cosine", "dot", "correlation", "dice", "jaccard", "hellinger", "hamming",
// other metrics are considered to be euclidean.
constexpr std::size_t n_angular_metrics = 10;
constexpr std::array<std::string_view, n_angular_metrics> angular_metrics{{
    "cosine",
    "alternative-cosine",
    "correlation",
    "dot",
    "dice",
    "hamming",
    "hellinger",
    "alternative-hellinger",
    "jaccard",
    "alternative-jaccard",
}};

constexpr bool angular_metric_names_are_complete() {
  for (const auto metric : angular_metrics) {
    if (metric.empty()) {
      return false;
    }
  }
  return true;
}

static_assert(angular_metric_names_are_complete(),
              "angular_metrics entries must be non-empty");

bool is_angular_metric(const std::string &metric) {
  const std::string_view metric_view(metric.data(), metric.size());
  for (const auto angular_metric : angular_metrics) {
    if (metric_view == angular_metric) {
      return true;
    }
  }
  return false;
}

template <typename Tree>
std::size_t check_leaf_size(const std::vector<Tree> &rp_forest,
                            std::size_t leaf_size, bool verbose) {
  const std::size_t max_leaf_size = tdoann::find_max_leaf_size(rp_forest);
  if (max_leaf_size > leaf_size) {
    if (verbose) {
      tsmessage()
          << "Warning: max_leaf_size (" << max_leaf_size << ") > leaf_size ("
          << leaf_size << "): "
          << "either max_tree_depth is too low "
             "or your dataset is not well-suited to tree initialization -- "
             "consider a random initialization\n";
    }
  }
  return max_leaf_size;
}

template <typename In, typename Idx>
List search_tree_to_r(tdoann::SearchTree<In, Idx> &&search_tree) {
  const std::size_t n_nodes = search_tree.hyperplanes.size();
  const std::size_t n_hyperplane_cols = search_tree.hyperplanes[0].size();

  NumericVector offsets(n_nodes);
  NumericMatrix hyperplanes(n_nodes, n_hyperplane_cols);
  IntegerMatrix children(n_nodes, 2);

  for (std::size_t i = 0; i < n_nodes; ++i) {
    children(i, 0) = search_tree.children[i].first;
    children(i, 1) = search_tree.children[i].second;

    offsets[i] = search_tree.offsets[i];

    for (std::size_t j = 0; j < n_hyperplane_cols; ++j) {
      hyperplanes(i, j) = search_tree.hyperplanes[i][j];
    }
  }
  IntegerVector indices(search_tree.indices.begin(), search_tree.indices.end());

  return List::create(_("hyperplanes") = hyperplanes, _("offsets") = offsets,
                      _("children") = children, _("indices") = indices,
                      _("leaf_size") = search_tree.leaf_size);
}

template <typename In, typename Idx>
List search_forest_to_r(std::vector<tdoann::SearchTree<In, Idx>> &search_forest,
                        const std::string &metric) {
  const auto n_trees = search_forest.size();
  List forest_list(n_trees);

  for (std::size_t i = 0; i < n_trees; ++i) {
    forest_list[i] = search_tree_to_r(std::move(search_forest[i]));
  }
  return List::create(_("trees") = forest_list,
                      _("margin") = margin_type_to_string(MarginType::EXPLICIT),
                      _("actual_metric") = metric, _("version") = "0.0.12");
}

template <typename Idx>
List search_tree_implicit_to_r(tdoann::SearchTreeImplicit<Idx> &&search_tree) {
  const auto n_nodes = search_tree.children.size();

  IntegerMatrix children(n_nodes, 2);
  IntegerMatrix normal_indices(n_nodes, 2);
  for (std::size_t i = 0; i < n_nodes; ++i) {
    children(i, 0) = search_tree.children[i].first;
    children(i, 1) = search_tree.children[i].second;

    normal_indices(i, 0) = search_tree.normal_indices[i].first;
    normal_indices(i, 1) = search_tree.normal_indices[i].second;
  }

  IntegerVector indices(search_tree.indices.begin(), search_tree.indices.end());

  return List::create(_("normal_indices") = normal_indices,
                      _("children") = children, _("indices") = indices,
                      _("leaf_size") = search_tree.leaf_size);
}

template <typename Idx>
List search_forest_implicit_to_r(
    std::vector<tdoann::SearchTreeImplicit<Idx>> &search_forest,
    const std::string &metric) {
  const auto n_trees = search_forest.size();
  List forest_list(n_trees);

  for (std::size_t i = 0; i < n_trees; ++i) {
    List tree_list = search_tree_implicit_to_r(std::move(search_forest[i]));
    forest_list[i] = tree_list;
  }

  return List::create(_("trees") = forest_list,
                      _("margin") = margin_type_to_string(MarginType::IMPLICIT),
                      _("actual_metric") = metric, _("version") = "0.0.12");
}

template <typename In, typename Idx>
List sparse_search_tree_to_r(tdoann::SparseSearchTree<In, Idx> &&search_tree) {
  const std::size_t n_nodes = search_tree.hyperplanes_ind.size();

  // Determine total size for hyperplanes_data and hyperplanes_ind
  std::size_t total_size = 0;
  for (std::size_t i = 0; i < n_nodes; ++i) {
    total_size += search_tree.hyperplanes_ind[i].size();
  }
  if (total_size > RNND_MAX_IDX) {
    Rcpp::stop("Sparse tree hyperplane offsets exceed the R integer limit");
  }

  NumericVector hyperplanes_data(total_size);
  IntegerVector hyperplanes_ind(total_size);
  IntegerVector hyperplanes_ptr(n_nodes + 1);

  NumericVector offsets(n_nodes);
  IntegerMatrix children(n_nodes, 2);

  int current_index = 0;
  for (std::size_t i = 0; i < n_nodes; ++i) {
    hyperplanes_ptr[i] = current_index;
    std::copy(search_tree.hyperplanes_ind[i].begin(),
              search_tree.hyperplanes_ind[i].end(),
              hyperplanes_ind.begin() + current_index);
    std::copy(search_tree.hyperplanes_data[i].begin(),
              search_tree.hyperplanes_data[i].end(),
              hyperplanes_data.begin() + current_index);
    current_index += static_cast<int>(search_tree.hyperplanes_ind[i].size());

    children(i, 0) = search_tree.children[i].first;
    children(i, 1) = search_tree.children[i].second;
    offsets[i] = search_tree.offsets[i];
  }
  hyperplanes_ptr[n_nodes] = current_index;

  IntegerVector indices(search_tree.indices.begin(), search_tree.indices.end());

  return List::create(_("hyperplanes_ind") = hyperplanes_ind,
                      _("hyperplanes_data") = hyperplanes_data,
                      _("hyperplanes_ptr") = hyperplanes_ptr,
                      _("offsets") = offsets, _("children") = children,
                      _("indices") = indices,
                      _("leaf_size") = search_tree.leaf_size);
}

template <typename In, typename Idx>
List sparse_search_forest_to_r(
    std::vector<tdoann::SparseSearchTree<In, Idx>> &search_forest,
    const std::string &metric) {
  const auto n_trees = search_forest.size();
  List forest_list(n_trees);

  for (std::size_t i = 0; i < n_trees; ++i) {
    List tree_list = sparse_search_tree_to_r(std::move(search_forest[i]));
    forest_list[i] = tree_list;
  }
  return List::create(_("trees") = forest_list,
                      _("margin") = margin_type_to_string(MarginType::EXPLICIT),
                      _("actual_metric") = metric, _("version") = "0.0.12");
}

template <typename In, typename Idx, typename Tree = tdoann::RPTree<In, Idx>>
std::vector<Tree>
build_rp_forest(const std::vector<In> &data_vec, std::size_t ndim,
                const std::string &metric, uint32_t n_trees, uint32_t leaf_size,
                uint32_t max_tree_depth, std::size_t n_threads, bool verbose,
                const tdoann::Executor &executor) {
  bool angular = is_angular_metric(metric);
  rnndescent::ParallelIntRNGAdapter<Idx, rnndescent::DQIntSampler> rng_provider;
  if (verbose) {
    tsmessage() << "Using" << (angular ? " angular " : " euclidean ")
                << "margin calculation\n";
  }
  RPProgress forest_progress(verbose);
  if constexpr (std::is_same_v<Tree, tdoann::RPLeafTree<Idx>>) {
    const auto n_points = data_vec.size() / ndim;
    // Share scans only when each worker has more than a local subtree's work.
    if (metric == "cosine" && n_threads > 1 && n_trees > 1 &&
        max_tree_depth > 0 &&
        n_points / n_threads >
            rnndescent::shared_forest::local_subtree_rows(ndim, leaf_size) &&
        n_points <= rnndescent::shared_forest::no_plane / n_trees) {
      if (verbose) {
        tsmessage() << "Sharing dense angular projections across trees\n";
      }
      return rnndescent::shared_forest::build_compact<true>(
          data_vec, ndim, n_trees, leaf_size, max_tree_depth, rng_provider,
          n_threads, forest_progress, executor);
    }
    if (n_threads > 1 && (metric == "euclidean" || metric == "sqeuclidean") &&
        max_tree_depth > 0 && n_points > leaf_size) {
      if (verbose) {
        tsmessage() << "Sharing dense Euclidean projections across trees\n";
      }
      if (n_trees <= rnndescent::shared_forest::no_plane / n_points) {
        return rnndescent::shared_forest::build_compact<false>(
            data_vec, ndim, n_trees, leaf_size, max_tree_depth, rng_provider,
            n_threads, forest_progress, executor);
      }
      return rnndescent::shared_forest::build(
          data_vec, ndim, n_trees, leaf_size, max_tree_depth, rng_provider,
          n_threads, forest_progress, executor);
    }
  }
  return tdoann::make_forest<In, Idx, Tree>(
      data_vec, ndim, n_trees, leaf_size, max_tree_depth, rng_provider, angular,
      n_threads, forest_progress, executor);
}

template <typename In, typename Idx,
          typename Tree = tdoann::SparseRPTree<In, Idx>>
std::vector<Tree> build_sparse_rp_forest(
    const std::vector<In> &data_vec, const std::vector<std::size_t> &ind_vec,
    const std::vector<std::size_t> &ptr_vec, std::size_t ndim,
    const std::string &metric, uint32_t n_trees, uint32_t leaf_size,
    uint32_t max_tree_depth, std::size_t n_threads, bool verbose,
    const tdoann::Executor &executor, bool indexed = false) {
  bool angular = is_angular_metric(metric);
  rnndescent::ParallelIntRNGAdapter<Idx, rnndescent::DQIntSampler> rng_provider;
  if (verbose) {
    tsmessage() << "Using" << (angular ? " angular " : " euclidean ")
                << "margin calculation\n";
  }
  RPProgress forest_progress(verbose);
  return tdoann::make_sparse_forest<In, Idx, Tree>(
      ind_vec, ptr_vec, data_vec, ndim, n_trees, leaf_size, max_tree_depth,
      rng_provider, angular, n_threads, forest_progress, executor, indexed);
}

template <typename Tree, typename BuildForest>
auto prepare_initialization_leaves(std::vector<Tree> &full_forest,
                                   const BuildForest &build_forest,
                                   bool ret_forest, std::size_t leaf_size,
                                   bool verbose) {
  auto pack = [&](const auto &forest) {
    if (verbose) {
      tsmessage() << "Extracting leaf array from forest\n";
    }
    const auto width = check_leaf_size(forest, leaf_size, verbose);
    auto leaves = tdoann::get_leaves_from_forest(forest, width);
    if (verbose) {
      tsmessage() << "Creating knn using " << leaves.size() / width
                  << " leaves\n";
    }
    return std::make_pair(std::move(leaves), width);
  };

  if (ret_forest) {
    full_forest = build_forest(Tree{});
    return pack(full_forest);
  }
  using LeafTree = tdoann::RPLeafTree<typename Tree::Index>;
  return pack(build_forest(LeafTree{}));
}

// R stores columns contiguously. Transpose directly into the float rows
// consumed by the forest, then by leaf scoring and refinement.
static auto import_observation_rows(const NumericMatrix &data,
                                    const std::string &metric,
                                    std::size_t threads) {
  const auto *source = data.begin();
  const std::size_t rows = data.nrow(), cols = data.ncol();
  if (is_probability_metric(metric) &&
      std::any_of(source, source + data.size(),
                  [](double x) { return x < 0; })) {
    Rcpp::stop("metric '" + metric +
               "' requires non-negative feature values in 'data'");
  }
  std::vector<float> result(data.size());
  constexpr std::size_t tile = 32;
  auto copy = [&](std::size_t first, std::size_t last) {
    for (auto base = first; base < last; base += tile) {
      const auto end = std::min(base + tile, last);
      for (std::size_t col = 0; col < cols; ++col) {
        for (auto row = base; row < end; ++row) {
          result[row * cols + col] =
              static_cast<float>(source[col * rows + row]);
        }
      }
    }
  };
  RParallelExecutor{}.parallel_for(0, rows, copy, threads, tile);
  return result;
}

using DenseLeaves = std::pair<std::vector<RNN_DEFAULT_IDX>, std::size_t>;

// Only the forest sees raw features. Its leaves and the graph use row IDs,
// so the same normalized buffer can score the seed and every descent round.
static List score_normalized_leaves(std::vector<float> data, std::size_t ndim,
                                    const std::string &metric,
                                    DenseLeaves leaves, uint32_t k,
                                    bool include_self, bool unzero,
                                    std::size_t n_threads, bool verbose,
                                    Rcpp::Nullable<List> descent) {
  rnndescent::NormalizedBuildDistance distance(std::move(data), ndim, metric,
                                               n_threads);
  RPProgress progress(verbose);
  RParallelExecutor executor;
  auto seed = [&] {
    auto heap =
        tdoann::init_rp_tree(distance, leaves.first, leaves.second, k,
                             include_self, n_threads, progress, executor);
    decltype(leaves.first){}.swap(leaves.first);
    return heap_to_r(heap, n_threads, progress, executor,
                     descent.isNotNull() || unzero);
  }();
  if (descent.isNull()) {
    return seed;
  }
  return refine_dense_tree(distance, ndim, seed, metric, List(descent),
                           n_threads, verbose);
}

// [[Rcpp::export]]
List rnn_rp_tree_knn_explicit(const NumericMatrix &data, uint32_t nnbrs,
                              const std::string &metric, uint32_t n_trees,
                              uint32_t leaf_size, uint32_t max_tree_depth,
                              bool include_self, bool unzero = true,
                              bool ret_forest = false,
                              std::size_t n_threads = 0, bool verbose = false,
                              Rcpp::Nullable<List> row_descent = R_NilValue,
                              bool obs_rows = true) {
  using Idx = RNN_DEFAULT_IDX;
  using In = RNN_DEFAULT_IN;

  const bool rows = row_descent.isNotNull() && obs_rows;
  const std::size_t ndim = rows ? data.ncol() : data.nrow();
  auto data_vec = rows ? import_observation_rows(data, metric, n_threads)
                       : dense_build_rows(data, metric);

  RParallelExecutor executor;
  std::vector<tdoann::RPTree<In, Idx>> rp_forest;
  auto build_forest = [&](auto tree) {
    using Tree = decltype(tree);
    return build_rp_forest<In, Idx, Tree>(data_vec, ndim, metric, n_trees,
                                          leaf_size, max_tree_depth, n_threads,
                                          verbose, executor);
  };
  auto leaves = prepare_initialization_leaves(rp_forest, build_forest,
                                              ret_forest, leaf_size, verbose);
  auto with_forest = [&](List result) {
    if (ret_forest) {
      auto forest = tdoann::convert_rp_forest(
          rp_forest, rows ? data.nrow() : data.ncol(), ndim);
      result["forest"] = search_forest_to_r(forest, metric);
    }
    return result;
  };

  if (rnndescent::uses_normalized_build_rows(metric)) {
    return with_forest(score_normalized_leaves(
        std::move(data_vec), ndim, metric, std::move(leaves), nnbrs,
        include_self, unzero, n_threads, verbose, row_descent));
  }

  RPProgress knn_progress(verbose);

  using LeafCosine =
      rnndescent::CosineSelfDistance<rnndescent::CosineBuildStage::leaf>;
  auto leaf_heap = [&](const auto &distance) {
    auto score = [&](const auto &...batch) {
      return tdoann::init_rp_tree(distance, leaves.first, leaves.second, nnbrs,
                                  include_self, n_threads, knn_progress,
                                  executor, batch...);
    };
    if constexpr (std::is_same_v<std::decay_t<decltype(distance)>,
                                 LeafCosine>) {
      const auto kernel = distance.batch_kernel();
      return score(kernel.evaluate);
    } else {
      if (!ret_forest && n_threads > 1 && metric == "sqeuclidean" &&
          distance.get_nx() > 0) {
        using Kernel = rnndescent::DenseDistanceFour<RNN_DEFAULT_DIST, Idx>;
        const auto *reference = &*distance.get_x(0);
        return score([reference, ndim](Idx anchor,
                                       const Kernel::Targets &targets) {
          return Kernel::run<rnndescent::DenseBatchMetric::squared_euclidean>(
              reference, ndim, anchor, targets);
        });
      }
      return score();
    }
  };

  if (rows) {
    auto seed_graph = [&](const auto &distance) {
      auto heap = leaf_heap(distance);
      decltype(leaves.first){}.swap(leaves.first);
      return heap_to_r(heap, n_threads, knn_progress, executor);
    };
    if (metric == "cosine") {
      LeafCosine distance(std::move(data_vec), ndim);
      auto seed = seed_graph(distance);
      auto refinement = std::move(distance).refinement();
      const auto kernel = refinement.batch_kernel();
      return refine_dense_tree(refinement, ndim, seed, metric,
                               List(row_descent), n_threads, verbose, &kernel);
    }
    auto distance =
        create_self_distance_calculator(std::move(data_vec), ndim, metric);
    auto seed = seed_graph(distance);
    return refine_dense_tree(distance, ndim, seed, metric, List(row_descent),
                             n_threads, verbose);
  }

  // A standalone forest can release the features before allocating its R graph.
  auto heap = metric == "cosine"
                  ? leaf_heap(LeafCosine(std::move(data_vec), ndim))
                  : leaf_heap(create_self_distance_calculator(
                        std::move(data_vec), ndim, metric));
  return with_forest(
      heap_to_r(heap, n_threads, knn_progress, executor, unzero));
}

// [[Rcpp::export]]
List rnn_sparse_rp_tree_knn_explicit(
    const IntegerVector &ind, const IntegerVector &ptr,
    const NumericVector &data, std::size_t ndim, uint32_t nnbrs,
    const std::string &metric, uint32_t n_trees, uint32_t leaf_size,
    uint32_t max_tree_depth, bool include_self, bool unzero = true,
    bool ret_forest = false, std::size_t n_threads = 0, bool verbose = false) {
  using Idx = RNN_DEFAULT_IDX;
  using In = RNN_DEFAULT_IN;

  auto data_vec = is_probability_metric(metric)
                      ? r_to_vec_for_probability<In>(data, metric)
                      : r_to_vec<In>(data);
  auto ind_vec = r_to_vec<std::size_t>(ind);
  auto ptr_vec = r_to_vec<std::size_t>(ptr);

  const std::size_t nobs = ptr.size() - 1;

  RParallelExecutor executor;
  std::vector<tdoann::SparseRPTree<In, Idx>> rp_forest;
  const bool indexed = metric == "cosine" && ret_forest && n_threads > 1;
  auto build_forest = [&](auto tree) {
    using Tree = decltype(tree);
    return build_sparse_rp_forest<In, Idx, Tree>(
        data_vec, ind_vec, ptr_vec, ndim, metric, n_trees, leaf_size,
        max_tree_depth, n_threads, verbose, executor, indexed);
  };
  auto [leaf_array, max_leaf_size] = prepare_initialization_leaves(
      rp_forest, build_forest, ret_forest, leaf_size, verbose);

  RPProgress knn_progress(verbose);
  auto distance_ptr =
      create_sparse_self_distance(std::move(ind_vec), std::move(ptr_vec),
                                  std::move(data_vec), ndim, metric);
  auto neighbor_heap =
      tdoann::init_rp_tree(*distance_ptr, leaf_array, max_leaf_size, nnbrs,
                           include_self, n_threads, knn_progress, executor);
  auto nn_list =
      heap_to_r(neighbor_heap, n_threads, knn_progress, executor, unzero);

  if (ret_forest) {
    auto search_forest = tdoann::convert_rp_forest(rp_forest, nobs, ndim);
    List search_forest_r = sparse_search_forest_to_r(search_forest, metric);
    nn_list["forest"] = search_forest_r;
  }

  return nn_list;
}

static DenseLeaves build_implicit_leaves(
    const tdoann::BaseDistance<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX> &distance,
    std::size_t ndim, const std::string &metric, uint32_t n_trees,
    uint32_t leaf_size, uint32_t max_tree_depth, std::size_t n_threads,
    bool verbose, List *forest) {
  using Out = RNN_DEFAULT_DIST;
  using Idx = RNN_DEFAULT_IDX;
  RParallelExecutor executor;
  rnndescent::ParallelIntRNGAdapter<Idx, rnndescent::DQIntSampler> rng_provider;
  RPProgress forest_progress(verbose);
  std::vector<tdoann::RPTreeImplicit<Idx>> rp_forest;
  auto build_forest = [&](auto tree) {
    using Tree = decltype(tree);
    return tdoann::make_forest<Out, Idx, Tree>(
        distance, ndim, n_trees, leaf_size, max_tree_depth, rng_provider,
        n_threads, forest_progress, executor);
  };
  auto leaves = prepare_initialization_leaves(
      rp_forest, build_forest, forest != nullptr, leaf_size, verbose);
  if (forest) {
    auto search_forest =
        tdoann::convert_rp_forest(rp_forest, distance.get_nx(), ndim);
    *forest = search_forest_implicit_to_r(search_forest, metric);
  }
  return leaves;
}

tdoann::NNHeap<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX> implicit_leaf_heap(
    const tdoann::BaseDistance<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX> &distance,
    std::size_t ndim, uint32_t nnbrs, const std::string &metric,
    uint32_t n_trees, uint32_t leaf_size, uint32_t max_tree_depth,
    bool include_self, std::size_t n_threads, bool verbose, List *forest) {
  auto leaves =
      build_implicit_leaves(distance, ndim, metric, n_trees, leaf_size,
                            max_tree_depth, n_threads, verbose, forest);
  RPProgress progress(verbose);
  return tdoann::init_rp_tree(distance, leaves.first, leaves.second, nnbrs,
                              include_self, n_threads, progress,
                              RParallelExecutor{});
}

List rp_tree_knn_implicit_impl(
    const tdoann::BaseDistance<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX> &distance,
    std::size_t ndim, uint32_t nnbrs, const std::string &metric,
    uint32_t n_trees, uint32_t leaf_size, uint32_t max_tree_depth,
    bool include_self, bool unzero = true, bool ret_forest = false,
    std::size_t n_threads = 0, bool verbose = false) {
  List forest;
  auto neighbors = implicit_leaf_heap(
      distance, ndim, nnbrs, metric, n_trees, leaf_size, max_tree_depth,
      include_self, n_threads, verbose, ret_forest ? &forest : nullptr);
  RParallelExecutor executor;
  RPProgress progress(verbose);
  auto result = heap_to_r(neighbors, n_threads, progress, executor, unzero);
  if (ret_forest) {
    result["forest"] = forest;
  }
  return result;
}

// [[Rcpp::export]]
List rnn_sparse_rp_tree_knn_implicit(
    const IntegerVector &ind, const IntegerVector &ptr,
    const NumericVector &data, std::size_t ndim, uint32_t nnbrs,
    const std::string &metric, uint32_t n_trees, uint32_t leaf_size,
    uint32_t max_tree_depth, bool include_self, bool unzero = true,
    bool ret_forest = false, std::size_t n_threads = 0, bool verbose = false) {
  auto distance_ptr = create_sparse_self_distance(ind, ptr, data, ndim, metric);
  return rp_tree_knn_implicit_impl(*distance_ptr, ndim, nnbrs, metric, n_trees,
                                   leaf_size, max_tree_depth, include_self,
                                   unzero, ret_forest, n_threads, verbose);
}

// [[Rcpp::export]]
List rnn_rp_tree_knn_implicit(const NumericMatrix &data, uint32_t nnbrs,
                              const std::string &metric, uint32_t n_trees,
                              uint32_t leaf_size, uint32_t max_tree_depth,
                              bool include_self, bool unzero = true,
                              bool ret_forest = false,
                              std::size_t n_threads = 0, bool verbose = false,
                              Rcpp::Nullable<List> descent = R_NilValue) {
  if (rnndescent::uses_normalized_build_rows(metric)) {
    // Implicit splits compare raw rows using the original scalar metric.
    // Transfer their storage to the leaf scorer once the forest is complete.
    struct SplitDistance
        : tdoann::SelfDistanceCalculator<float, float, RNN_DEFAULT_IDX> {
      using SelfDistanceCalculator::SelfDistanceCalculator;
      auto release_rows() && { return std::move(x); }
    };
    const auto raw_score = get_metric_map<float, float>().at(metric);
    SplitDistance splits(dense_build_rows(data, metric), data.nrow(),
                         raw_score);
    List forest;
    auto leaves = build_implicit_leaves(
        splits, data.nrow(), metric, n_trees, leaf_size, max_tree_depth,
        n_threads, verbose, ret_forest ? &forest : nullptr);
    auto result =
        score_normalized_leaves(std::move(splits).release_rows(), data.nrow(),
                                metric, std::move(leaves), nnbrs, include_self,
                                unzero, n_threads, verbose, descent);
    if (ret_forest) {
      result["forest"] = forest;
    }
    return result;
  }
  auto distance_ptr = create_self_distance(data, metric);
  return rp_tree_knn_implicit_impl(
      *distance_ptr, data.nrow(), nnbrs, metric, n_trees, leaf_size,
      max_tree_depth, include_self, unzero, ret_forest, n_threads, verbose);
}

// [[Rcpp::export]]
List rnn_logical_rp_tree_knn_implicit(
    const LogicalMatrix &data, uint32_t nnbrs, const std::string &metric,
    uint32_t n_trees, uint32_t leaf_size, uint32_t max_tree_depth,
    bool include_self, bool unzero = true, bool ret_forest = false,
    std::size_t n_threads = 0, bool verbose = false) {
  auto distance_ptr = create_self_distance(data, metric);
  return rp_tree_knn_implicit_impl(
      *distance_ptr, data.nrow(), nnbrs, metric, n_trees, leaf_size,
      max_tree_depth, include_self, unzero, ret_forest, n_threads, verbose);
}

// [[Rcpp::export]]
List rnn_rp_forest_build(const NumericMatrix &data, const std::string &metric,
                         uint32_t n_trees, uint32_t leaf_size,
                         uint32_t max_tree_depth, std::size_t n_threads = 0,
                         bool verbose = false) {
  using Idx = RNN_DEFAULT_IDX;
  using In = RNN_DEFAULT_IN;

  const std::size_t ndim = data.nrow();
  auto data_vec = is_probability_metric(metric)
                      ? r_to_vec_for_probability<In>(data, metric)
                      : r_to_vec<In>(data);

  RParallelExecutor executor;
  auto rp_forest =
      build_rp_forest<In, Idx>(data_vec, ndim, metric, n_trees, leaf_size,
                               max_tree_depth, n_threads, verbose, executor);
  check_leaf_size(rp_forest, leaf_size, verbose);
  auto search_forest = tdoann::convert_rp_forest(rp_forest, data.ncol(), ndim);

  return search_forest_to_r(search_forest, metric);
}

// [[Rcpp::export]]
List rnn_hub_forest_build(const NumericMatrix &data,
                          const IntegerVector &degree,
                          const std::string &metric, uint32_t leaf_size,
                          uint32_t max_tree_depth, std::size_t n_threads = 0) {
  using Idx = RNN_DEFAULT_IDX;
  using In = RNN_DEFAULT_IN;
  if (data.nrow() == 0 || data.ncol() == 0 || degree.size() != data.ncol() ||
      leaf_size == 0) {
    Rcpp::stop("Hub tree requires nonempty data, one degree per point and a "
               "positive leaf size");
  }

  std::vector<tdoann::SearchTree<In, Idx>> forest;
  {
    const auto values = r_to_vec<In>(data);
    const auto degrees = r_to_vec<int>(degree);
    rnndescent::HubTreeBuilder<In, Idx> builder(values, degrees, data.nrow(),
                                                leaf_size, max_tree_depth);
    forest.push_back(
        builder.make_tree(n_threads, [] { Rcpp::checkUserInterrupt(); }));
  }
  Rcpp::checkUserInterrupt();
  return search_forest_to_r(forest, metric);
}

// [[Rcpp::export]]
List rnn_sparse_rp_forest_build(const IntegerVector &ind,
                                const IntegerVector &ptr,
                                const NumericVector &data, std::size_t ndim,
                                const std::string &metric, uint32_t n_trees,
                                uint32_t leaf_size, uint32_t max_tree_depth,
                                std::size_t n_threads = 0,
                                bool verbose = false) {
  using Idx = RNN_DEFAULT_IDX;
  using In = RNN_DEFAULT_IN;

  const std::size_t nobs = ptr.size() - 1;

  auto data_vec = is_probability_metric(metric)
                      ? r_to_vec_for_probability<In>(data, metric)
                      : r_to_vec<In>(data);
  auto ind_vec = r_to_vec<std::size_t>(ind);
  auto ptr_vec = r_to_vec<std::size_t>(ptr);

  RParallelExecutor executor;
  auto rp_forest = build_sparse_rp_forest<In, Idx>(
      data_vec, ind_vec, ptr_vec, ndim, metric, n_trees, leaf_size,
      max_tree_depth, n_threads, verbose, executor);

  auto search_forest = tdoann::convert_rp_forest(rp_forest, nobs, ndim);
  return sparse_search_forest_to_r(search_forest, metric);
}

template <typename Out, typename Idx>
List rnn_rp_forest_implicit_build_impl(
    const tdoann::BaseDistance<Out, Idx> &distance, const std::string &metric,
    std::size_t nobs, std::size_t ndim, uint32_t n_trees, uint32_t leaf_size,
    uint32_t max_tree_depth, std::size_t n_threads, bool verbose) {

  RParallelExecutor executor;
  rnndescent::ParallelIntRNGAdapter<Idx, rnndescent::DQIntSampler> rng_provider;
  RPProgress forest_progress(verbose);
  auto rp_forest =
      tdoann::make_forest(distance, ndim, n_trees, leaf_size, max_tree_depth,
                          rng_provider, n_threads, forest_progress, executor);
  auto search_forest = tdoann::convert_rp_forest(rp_forest, nobs, ndim);

  return search_forest_implicit_to_r(search_forest, metric);
}

// [[Rcpp::export]]
List rnn_rp_forest_implicit_build(const NumericMatrix &data,
                                  const std::string &metric, uint32_t n_trees,
                                  uint32_t leaf_size, uint32_t max_tree_depth,
                                  std::size_t n_threads = 0,
                                  bool verbose = false) {
  const std::size_t ndim = data.nrow();
  const std::size_t nobs = data.ncol();
  auto distance_ptr = create_self_distance(data, metric);

  return rnn_rp_forest_implicit_build_impl(*distance_ptr, metric, nobs, ndim,
                                           n_trees, leaf_size, max_tree_depth,
                                           n_threads, verbose);
}

// [[Rcpp::export]]
List rnn_logical_rp_forest_implicit_build(const LogicalMatrix &data,
                                          const std::string &metric,
                                          uint32_t n_trees, uint32_t leaf_size,
                                          uint32_t max_tree_depth,
                                          std::size_t n_threads = 0,
                                          bool verbose = false) {
  const std::size_t ndim = data.nrow();
  const std::size_t nobs = data.ncol();
  auto distance_ptr = create_self_distance(data, metric);

  return rnn_rp_forest_implicit_build_impl(*distance_ptr, metric, nobs, ndim,
                                           n_trees, leaf_size, max_tree_depth,
                                           n_threads, verbose);
}

// [[Rcpp::export]]
List rnn_sparse_rp_forest_implicit_build(
    const IntegerVector &ind, const IntegerVector &ptr,
    const NumericVector &data, std::size_t ndim, const std::string &metric,
    uint32_t n_trees, uint32_t leaf_size, uint32_t max_tree_depth,
    std::size_t n_threads = 0, bool verbose = false) {
  const std::size_t nobs = ptr.size() - 1;
  auto distance_ptr = create_sparse_self_distance(ind, ptr, data, ndim, metric);

  return rnn_rp_forest_implicit_build_impl(*distance_ptr, metric, nobs, ndim,
                                           n_trees, leaf_size, max_tree_depth,
                                           n_threads, verbose);
}

template <typename Out, typename Idx>
List rnn_rp_forest_search_implicit(
    const tdoann::BaseDistance<Out, Idx> &distance, const List &search_forest,
    uint32_t n_nbrs, bool cache, std::size_t n_threads, bool verbose,
    std::size_t queries_per_worker = 1) {
  auto search_forest_cpp = r_to_search_forest_implicit<Idx>(search_forest);

  rnndescent::ParallelIntRNGAdapter<Idx, rnndescent::DQIntSampler> rng_provider;
  RParallelExecutor executor;
  RPProgress progress(verbose);
  auto nn_heap = tdoann::search_forest(search_forest_cpp, distance, n_nbrs,
                                       rng_provider, cache, n_threads, progress,
                                       executor, queries_per_worker);
  return heap_to_r(nn_heap);
}

template <typename Matrix>
List rp_forest_search(const Matrix &query, const Matrix &reference,
                      const List &search_forest, uint32_t n_nbrs,
                      const std::string &metric, bool cache,
                      std::size_t n_threads, bool verbose = false,
                      bool check_reference_during_copy = false,
                      SEXP prepared_query = R_NilValue) {
  RParallelExecutor executor;
  std::string margin_type = search_forest["margin"];

  if (margin_type == margin_type_to_string(MarginType::EXPLICIT)) {
    auto distance_ptr = [&] {
      if constexpr (std::is_same_v<Matrix, NumericMatrix>) {
        return create_query_vector_distance(reference, query, metric,
                                            check_reference_during_copy);
      } else {
        return create_query_vector_distance(reference, query, metric);
      }
    }();

    using In = typename tdoann::DistanceTraits<decltype(distance_ptr)>::Input;
    using Idx = typename tdoann::DistanceTraits<decltype(distance_ptr)>::Index;

    auto search_forest_cpp = r_to_search_forest<In, Idx>(search_forest);

    rnndescent::ParallelIntRNGAdapter<Idx, rnndescent::DQIntSampler>
        rng_provider;
    RPProgress progress(verbose);
    auto nn_heap = tdoann::search_forest(search_forest_cpp, *distance_ptr,
                                         n_nbrs, rng_provider, cache, n_threads,
                                         progress, executor);
    auto result = heap_to_r(nn_heap);
    // Explicit logical trees use numeric vectors for their margins. The
    // graph still needs a packed calculator for binary metrics.
    const bool share_calculator =
        std::is_same_v<Matrix, NumericMatrix> ||
        !find_packed_distance_func<RNN_DEFAULT_DIST, Idx>(metric);
    if (prepared_query != R_NilValue && share_calculator) {
      prepared_query_slot(prepared_query) = std::move(distance_ptr);
    }
    return result;
  } else if (margin_type == margin_type_to_string(MarginType::IMPLICIT)) {
    auto distance_ptr = [&] {
      if constexpr (std::is_same_v<Matrix, NumericMatrix>) {
        return create_query_vector_distance(reference, query, metric);
      } else {
        return create_query_distance(reference, query, metric);
      }
    }();
    const bool packed =
        std::is_same_v<Matrix, LogicalMatrix> &&
        find_packed_distance_func<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX>(metric);
    auto result = rnn_rp_forest_search_implicit(
        *distance_ptr, search_forest, n_nbrs, cache, n_threads, verbose,
        packed ? tdoann::grouped_queries_per_worker : 1U);
    if (prepared_query != R_NilValue) {
      prepared_query_slot(prepared_query) = std::move(distance_ptr);
    }
    return result;
  } else {
    Rcpp::stop("Bad search forest type ", margin_type);
  }
}

// [[Rcpp::export]]
List rnn_rp_forest_search(const NumericMatrix &query,
                          const NumericMatrix &reference,
                          const List &search_forest, uint32_t n_nbrs,
                          const std::string &metric, bool cache,
                          std::size_t n_threads, bool verbose = false,
                          bool check_reference_during_copy = false,
                          SEXP prepared_query = R_NilValue) {
  return rp_forest_search(query, reference, search_forest, n_nbrs, metric,
                          cache, n_threads, verbose,
                          check_reference_during_copy, prepared_query);
}

// [[Rcpp::export]]
List rnn_logical_rp_forest_search(const LogicalMatrix &query,
                                  const LogicalMatrix &reference,
                                  const List &search_forest, uint32_t n_nbrs,
                                  const std::string &metric, bool cache,
                                  std::size_t n_threads, bool verbose = false,
                                  SEXP prepared_query = R_NilValue) {
  return rp_forest_search(query, reference, search_forest, n_nbrs, metric,
                          cache, n_threads, verbose, false, prepared_query);
}

// [[Rcpp::export]]
List rnn_sparse_rp_forest_search(
    const IntegerVector &ref_ind, const IntegerVector &ref_ptr,
    const NumericVector &ref_data, const IntegerVector &query_ind,
    const IntegerVector &query_ptr, const NumericVector &query_data,
    std::size_t ndim, const List &search_forest, uint32_t n_nbrs,
    const std::string &metric, bool cache, std::size_t n_threads,
    bool verbose = false, SEXP prepared_query = R_NilValue) {
  RParallelExecutor executor;
  std::string margin_type = search_forest["margin"];

  if (margin_type == margin_type_to_string(MarginType::EXPLICIT)) {
    auto distance_ptr = create_sparse_query_vector_distance(
        ref_ind, ref_ptr, ref_data, query_ind, query_ptr, query_data, ndim,
        metric);

    using In = typename tdoann::DistanceTraits<decltype(distance_ptr)>::Input;
    using Idx = typename tdoann::DistanceTraits<decltype(distance_ptr)>::Index;

    auto search_forest_cpp = r_to_sparse_search_forest<In, Idx>(search_forest);

    rnndescent::ParallelIntRNGAdapter<Idx, rnndescent::DQIntSampler>
        rng_provider;
    RPProgress progress(verbose);
    auto nn_heap = tdoann::search_forest(search_forest_cpp, *distance_ptr,
                                         n_nbrs, rng_provider, cache, n_threads,
                                         progress, executor);
    auto result = heap_to_r(nn_heap);
    if (prepared_query != R_NilValue) {
      prepared_query_slot(prepared_query) = std::move(distance_ptr);
    }
    return result;
  } else if (margin_type == margin_type_to_string(MarginType::IMPLICIT)) {
    auto distance_ptr =
        create_sparse_query_distance(ref_ind, ref_ptr, ref_data, query_ind,
                                     query_ptr, query_data, ndim, metric);
    auto result = rnn_rp_forest_search_implicit(
        *distance_ptr, search_forest, n_nbrs, cache, n_threads, verbose);
    if (prepared_query != R_NilValue) {
      prepared_query_slot(prepared_query) = std::move(distance_ptr);
    }
    return result;
  } else {
    Rcpp::stop("Bad search forest type ", margin_type);
  }
}

namespace {
// score_forest() only needs the member IDs and the child ranges of leaves.
// Copy these on the calling thread so workers never access an R object.
struct ScoringLeaves {
  using Index = RNN_DEFAULT_IDX;
  std::vector<Index> indices;
  std::vector<std::pair<int, int>> children;
  bool is_leaf(std::size_t) const { return true; }
};

ScoringLeaves scoring_leaves(const List &tree, bool implicit, int n_points) {
  const IntegerVector indices = tree["indices"];
  const IntegerMatrix children = tree["children"];
  Rcpp::LogicalVector leaves;
  if (implicit) {
    const IntegerMatrix normals = tree["normal_indices"];
    if (normals.ncol() != 2) {
      Rcpp::stop("Invalid implicit forest normal indices");
    }
    leaves = normals(_, 0) == -1;
  } else {
    const NumericVector offsets = tree["offsets"];
    leaves = Rcpp::is_na(offsets);
  }
  if (children.ncol() != 2 || leaves.size() != children.nrow()) {
    Rcpp::stop("Forest leaf markers and children must have matching rows");
  }

  ScoringLeaves result;
  result.indices.reserve(indices.size());
  for (const int id : indices) {
    if (id < -1 || id >= n_points) {
      Rcpp::stop("Forest member index out of range");
    }
    result.indices.push_back(static_cast<ScoringLeaves::Index>(id));
  }
  for (int i = 0; i < children.nrow(); ++i) {
    if (leaves[i]) {
      const int first = children(i, 0);
      const int last = children(i, 1);
      if (first < 0 || last < first || last > indices.size()) {
        Rcpp::stop("Forest leaf range outside member indices");
      }
      result.children.emplace_back(first, last);
    }
  }
  return result;
}
} // namespace

// [[Rcpp::export]]
List rnn_score_forest(const IntegerMatrix &idx, const List &search_forest,
                      uint32_t n_trees, std::size_t n_threads,
                      bool verbose = false) {
  if (!search_forest.containsElementNamed("margin")) {
    Rcpp::stop("Bad forest object passed");
  }
  const std::string margin = search_forest["margin"];
  const bool implicit = margin == margin_type_to_string(MarginType::IMPLICIT);
  if (!implicit && margin != margin_type_to_string(MarginType::EXPLICIT)) {
    Rcpp::stop("Unknown forest type: ", margin);
  }
  const List trees = search_forest["trees"];
  std::vector<ScoringLeaves> partitions;
  partitions.reserve(trees.size());
  for (const auto &tree : trees) {
    partitions.push_back(scoring_leaves(tree, implicit, idx.nrow()));
  }

  RPProgress progress(verbose);
  RParallelExecutor executor;
  const auto scores =
      tdoann::score_forest(partitions, r_to_idxt<RNN_DEFAULT_IDX>(idx),
                           idx.ncol(), n_threads, progress, executor);

  if (verbose) {
    auto min_it = std::min_element(scores.begin(), scores.end());
    auto max_it = std::max_element(scores.begin(), scores.end());

    double total = std::accumulate(scores.begin(), scores.end(), 0.0);
    double mean = total / static_cast<double>(scores.size());

    Rcpp::Rcerr << "Min score: " << *min_it << "\n"
                << "Max score: " << *max_it << "\n"
                << "Mean score: " << mean << "\n";
  }
  const std::vector<SEXP> original_trees(trees.begin(), trees.end());
  return List::create(
      _("trees") = tdoann::filter_top_n_trees(original_trees, scores, n_trees),
      _("margin") = margin, _("actual_metric") = search_forest["actual_metric"],
      _("version") = "0.0.12");
}
