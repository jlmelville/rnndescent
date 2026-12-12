//  rnndescent -- An R package for nearest neighbor descent
//
//  Copyright (C) 2026 James Melville
//  This file is part of rnndescent and is distributed under the terms of the
//  GNU General Public License, version 3 or later.

#ifndef RNN_RPTREE_FROM_R_H
#define RNN_RPTREE_FROM_R_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <Rcpp.h>

#include "rnn_util.h"
#include "tdoann/rptree.h"
#include "tdoann/rptreeimplicit.h"
#include "tdoann/rptreesparse.h"

enum class MarginType { EXPLICIT, IMPLICIT };

inline std::string margin_type_to_string(MarginType margin_type) {
  switch (margin_type) {
  case MarginType::EXPLICIT:
    return "explicit";
  case MarginType::IMPLICIT:
    return "implicit";
  }
  return "";
}

// Serialized search trees store children after their parent. Leaf children
// instead describe a half-open slice of the reference permutation.
template <typename IsLeaf>
void check_search_tree_structure(const Rcpp::IntegerMatrix &children,
                                 const Rcpp::IntegerVector &indices,
                                 int n_nodes, std::size_t n_reference,
                                 IsLeaf is_leaf) {
  if (n_nodes <= 0 || children.nrow() != n_nodes || children.ncol() != 2 ||
      static_cast<std::size_t>(indices.size()) != n_reference) {
    Rcpp::stop("Invalid search tree dimensions");
  }

  for (int i = 0; i < n_nodes; ++i) {
    const int left = children(i, 0);
    const int right = children(i, 1);
    if (is_leaf(i)) {
      if (left < 0 || right < left ||
          static_cast<std::size_t>(right) > n_reference) {
        Rcpp::stop("Invalid search tree leaf range");
      }
    } else {
      if (left <= i || right <= i || left >= n_nodes || right >= n_nodes) {
        Rcpp::stop("Invalid child topology in search tree");
      }
    }
  }

  if (std::any_of(indices.begin(), indices.end(), [n_reference](int index) {
        return index < 0 || static_cast<std::size_t>(index) >= n_reference;
      })) {
    Rcpp::stop("Invalid reference index in search tree members");
  }
}

inline void check_implicit_search_tree(const Rcpp::IntegerMatrix &children,
                                       const Rcpp::IntegerVector &indices,
                                       const Rcpp::IntegerMatrix &normals,
                                       std::size_t n_reference) {
  if (normals.ncol() != 2) {
    Rcpp::stop("Invalid implicit search tree dimensions");
  }
  check_search_tree_structure(
      children, indices, normals.nrow(), n_reference, [&](int i) {
        const int left = normals(i, 0);
        const int right = normals(i, 1);
        if (left == -1 && right == -1) {
          return true;
        }
        if (left < 0 || right < 0 ||
            static_cast<std::size_t>(left) >= n_reference ||
            static_cast<std::size_t>(right) >= n_reference) {
          Rcpp::stop("Invalid reference index in search tree normal");
        }
        return false;
      });
}

template <typename In, typename Idx>
tdoann::SearchTree<In, Idx> r_to_search_tree(Rcpp::List tree_list,
                                             std::size_t n_reference,
                                             std::size_t expected_ndim) {
  // n_nodes x ndim
  Rcpp::NumericMatrix hyperplanes = tree_list["hyperplanes"];
  // n_nodes
  Rcpp::NumericVector offsets = tree_list["offsets"];
  // n_nodes x 2
  Rcpp::IntegerMatrix children = tree_list["children"];
  // n_obs
  Rcpp::IntegerVector indices = tree_list["indices"];
  int leaf_size = tree_list["leaf_size"];

  const int n_nodes = hyperplanes.nrow();
  if (hyperplanes.ncol() < 0 ||
      static_cast<std::size_t>(hyperplanes.ncol()) != expected_ndim ||
      offsets.size() != n_nodes || leaf_size < 0) {
    Rcpp::stop("Invalid explicit search tree dimensions");
  }
  check_search_tree_structure(children, indices, n_nodes, n_reference,
                              [&](int i) { return std::isnan(offsets[i]); });

  const std::size_t ndim = expected_ndim;
  std::vector<std::vector<In>> cpp_hyperplanes(n_nodes, std::vector<In>(ndim));
  std::vector<In> cpp_offsets(n_nodes);
  std::vector<std::pair<std::size_t, std::size_t>> cpp_children(n_nodes);

  for (int i = 0; i < n_nodes; ++i) {
    for (std::size_t j = 0; j < ndim; ++j) {
      cpp_hyperplanes[i][j] = hyperplanes(i, j);
    }
    cpp_offsets[i] = offsets[i];
    cpp_children[i] = std::make_pair(children(i, 0), children(i, 1));
  }

  auto cpp_indices = r0_to_idx<Idx>(indices);

  return tdoann::SearchTree<In, Idx>(
      std::move(cpp_hyperplanes), std::move(cpp_offsets),
      std::move(cpp_children), std::move(cpp_indices), leaf_size);
}

template <typename Idx>
tdoann::SearchTreeImplicit<Idx>
r_to_search_tree_implicit(Rcpp::List tree_list, std::size_t n_reference) {
  // n_nodes x 2
  Rcpp::IntegerMatrix normal_indices = tree_list["normal_indices"];
  // n_nodes x 2
  Rcpp::IntegerMatrix children = tree_list["children"];
  // n_obs
  Rcpp::IntegerVector indices = tree_list["indices"];
  int leaf_size = tree_list["leaf_size"];

  const int n_nodes = children.nrow();
  if (leaf_size < 0) {
    Rcpp::stop("Invalid implicit search tree dimensions");
  }
  check_implicit_search_tree(children, indices, normal_indices, n_reference);

  std::vector<std::pair<Idx, Idx>> cpp_normal_indices(n_nodes);
  std::vector<std::pair<std::size_t, std::size_t>> cpp_children(n_nodes);

  for (int i = 0; i < n_nodes; ++i) {
    cpp_normal_indices[i] =
        std::make_pair(normal_indices(i, 0), normal_indices(i, 1));
    cpp_children[i] = std::make_pair(children(i, 0), children(i, 1));
  }

  auto cpp_indices = r0_to_idx<Idx>(indices);

  return tdoann::SearchTreeImplicit<Idx>(std::move(cpp_normal_indices),
                                         std::move(cpp_children),
                                         std::move(cpp_indices), leaf_size);
}

template <typename In, typename Idx>
std::vector<tdoann::SearchTree<In, Idx>>
r_to_search_forest(Rcpp::List forest_list, std::size_t n_reference,
                   std::size_t ndim) {
  if (not forest_list.containsElementNamed("margin")) {
    Rcpp::stop("Bad forest object passed");
  }
  const std::string &margin_type = forest_list["margin"];
  if (margin_type != margin_type_to_string(MarginType::EXPLICIT)) {
    Rcpp::stop("Unsupported margin type: ", margin_type);
  }

  const Rcpp::List &trees = forest_list["trees"];
  const std::size_t n_trees = trees.size();
  if (n_trees == 0) {
    Rcpp::stop("Search forest must contain at least one tree");
  }
  std::vector<tdoann::SearchTree<In, Idx>> search_forest(n_trees);

  for (std::size_t i = 0; i < n_trees; ++i) {
    search_forest[i] = r_to_search_tree<In, Idx>(trees[i], n_reference, ndim);
  }

  return search_forest;
}

template <typename Idx>
std::vector<tdoann::SearchTreeImplicit<Idx>>
r_to_search_forest_implicit(Rcpp::List forest_list, std::size_t n_reference) {
  if (not forest_list.containsElementNamed("margin")) {
    Rcpp::stop("Bad forest object passed");
  }
  const std::string margin_type = forest_list["margin"];
  if (margin_type != margin_type_to_string(MarginType::IMPLICIT)) {
    Rcpp::stop("Unsupported forest type: ", margin_type);
  }

  const Rcpp::List &trees = forest_list["trees"];
  const std::size_t n_trees = trees.size();
  if (n_trees == 0) {
    Rcpp::stop("Search forest must contain at least one tree");
  }
  std::vector<tdoann::SearchTreeImplicit<Idx>> search_forest(n_trees);
  for (std::size_t i = 0; i < n_trees; ++i) {
    search_forest[i] = r_to_search_tree_implicit<Idx>(trees[i], n_reference);
  }

  return search_forest;
}

template <typename In, typename Idx>
tdoann::SparseSearchTree<In, Idx>
r_to_sparse_search_tree(Rcpp::List tree_list, std::size_t n_reference,
                        std::size_t ndim) {
  Rcpp::NumericVector hyperplanes_data = tree_list["hyperplanes_data"];
  Rcpp::IntegerVector hyperplanes_ind = tree_list["hyperplanes_ind"];
  Rcpp::IntegerVector hyperplanes_ptr = tree_list["hyperplanes_ptr"];
  Rcpp::NumericVector offsets = tree_list["offsets"];
  Rcpp::IntegerMatrix children = tree_list["children"];
  Rcpp::IntegerVector indices = tree_list["indices"];
  int leaf_size = tree_list["leaf_size"];

  const int n_nodes = children.nrow();
  if (offsets.size() != n_nodes || hyperplanes_ptr.size() - 1 != n_nodes ||
      leaf_size < 0) {
    Rcpp::stop("Invalid sparse search tree dimensions");
  }
  rnndescent::check_sparse_storage(hyperplanes_ind, hyperplanes_ptr,
                                   hyperplanes_data.size(), ndim);
  check_search_tree_structure(children, indices, n_nodes, n_reference,
                              [&](int i) { return std::isnan(offsets[i]); });

  std::vector<In> hyperplanes_data_cpp(hyperplanes_data.begin(),
                                       hyperplanes_data.end());
  std::vector<std::size_t> hyperplanes_ind_cpp(hyperplanes_ind.begin(),
                                               hyperplanes_ind.end());
  std::vector<std::size_t> hyperplanes_ptr_cpp(hyperplanes_ptr.begin(),
                                               hyperplanes_ptr.end());
  std::vector<In> offsets_cpp(offsets.begin(), offsets.end());
  std::vector<std::pair<std::size_t, std::size_t>> children_cpp(n_nodes);
  for (int i = 0; i < n_nodes; ++i) {
    children_cpp[i] = {static_cast<std::size_t>(children(i, 0)),
                       static_cast<std::size_t>(children(i, 1))};
  }
  std::vector<Idx> indices_cpp(indices.begin(), indices.end());

  std::vector<std::vector<std::size_t>> hyperplanes_ind_nested(n_nodes);
  std::vector<std::vector<In>> hyperplanes_data_nested(n_nodes);
  for (int i = 0; i < n_nodes; ++i) {
    auto start_idx = hyperplanes_ptr_cpp[i];
    auto end_idx = hyperplanes_ptr_cpp[i + 1];
    hyperplanes_ind_nested[i].assign(hyperplanes_ind_cpp.begin() + start_idx,
                                     hyperplanes_ind_cpp.begin() + end_idx);
    hyperplanes_data_nested[i].assign(hyperplanes_data_cpp.begin() + start_idx,
                                      hyperplanes_data_cpp.begin() + end_idx);
  }

  return tdoann::SparseSearchTree<In, Idx>(
      std::move(hyperplanes_ind_nested), std::move(hyperplanes_data_nested),
      std::move(offsets_cpp), std::move(children_cpp), std::move(indices_cpp),
      leaf_size);
}

template <typename In, typename Idx>
std::vector<tdoann::SparseSearchTree<In, Idx>>
r_to_sparse_search_forest(Rcpp::List forest_list, std::size_t n_reference,
                          std::size_t ndim) {
  if (not forest_list.containsElementNamed("margin")) {
    Rcpp::stop("Bad forest object passed");
  }
  const std::string &margin_type = forest_list["margin"];
  if (margin_type != margin_type_to_string(MarginType::EXPLICIT)) {
    Rcpp::stop("Unsupported margin type: ", margin_type);
  }

  const Rcpp::List &trees = forest_list["trees"];
  const std::size_t n_trees = trees.size();
  if (n_trees == 0) {
    Rcpp::stop("Search forest must contain at least one tree");
  }
  std::vector<tdoann::SparseSearchTree<In, Idx>> search_forest(n_trees);
  for (std::size_t i = 0; i < n_trees; ++i) {
    search_forest[i] =
        r_to_sparse_search_tree<In, Idx>(trees[i], n_reference, ndim);
  }
  return search_forest;
}

#endif // RNN_RPTREE_FROM_R_H
