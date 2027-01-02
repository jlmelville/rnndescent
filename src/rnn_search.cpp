//  rnndescent -- An R package for nearest neighbor descent
//
//  Copyright (C) 2021 James Melville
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

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers,modernize-use-trailing-return-type,readability-magic-numbers)

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <ios>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <Rcpp.h>

#include "rnndescent/random.h"
#include "tdoann/distance.h"
#include "tdoann/distancebase.h"
#include "tdoann/distancebin.h"
#include "tdoann/heap.h"
#include "tdoann/nngraph.h"
#include "tdoann/rptree.h"
#include "tdoann/rptreeimplicit.h"
#include "tdoann/rptreesearch.h"
#include "tdoann/rptreesparse.h"
#include "tdoann/search.h"

#include "rnn_compact.h"
#include "rnn_distance.h"
#include "rnn_distance_batch.h"
#include "rnn_heaptor.h"
#include "rnn_init.h"
#include "rnn_parallel.h"
#include "rnn_prepared_index.h"
#include "rnn_progress.h"
#include "rnn_rtoheap.h"
#include "rnn_util.h"

using Rcpp::IntegerMatrix;
using Rcpp::IntegerVector;
using Rcpp::List;
using Rcpp::LogicalMatrix;
using Rcpp::NumericMatrix;
using Rcpp::NumericVector;
using Rcpp::RObject;

struct QueryOptions {
  double epsilon;
  double max_search_fraction;
  std::size_t n_threads;
  bool verbose;
  bool return_distances;
  RandomFill fill = RandomFill::permutation;
};

std::string fmt_double(double d, int precision = 2) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(precision) << d;
  return oss.str();
}

template <typename Out, typename Idx, typename Traverse>
RObject
query_with_traversal(const tdoann::BaseDistance<Out, Idx> &distance,
                     const tdoann::SparseAdjacency<Idx> &search_graph,
                     const IntegerMatrix &nn_idx, const NumericMatrix &nn_dist,
                     const QueryOptions &options, const Traverse &traverse) {
  const auto n_threads = options.n_threads;
  const auto verbose = options.verbose;
  const auto max_search_fraction = options.max_search_fraction;
  auto nn_heap = r_to_query_heap<tdoann::NNHeap<Out, Idx>>(nn_idx, nn_dist);

  auto max_distance_calculations =
      static_cast<std::size_t>(search_graph.n_points * max_search_fraction);

  if (max_search_fraction < 1 && verbose) {
    tsmessage() << "max distance calculation = " << max_distance_calculations
                << "\n";
  }
  // replace missing data with randomly chosen neighbors so all points have
  // k initial guesses
  fill_random(nn_heap, distance, n_threads, verbose, options.fill);

  std::vector<std::size_t> distance_counts(nn_heap.n_points, 0);
  RParallelExecutor executor;
  RPProgress progress(verbose);
  traverse(nn_heap, max_distance_calculations, distance_counts, progress,
           executor);

  if (verbose) {
    std::size_t min_count = 0UL;
    std::size_t max_count = 0UL;
    std::size_t sum_counts = 0UL;
    double n_points = static_cast<double>(search_graph.n_points);
    if (!distance_counts.empty()) {
      min_count = distance_counts.front();
      max_count = distance_counts.front();
    }
    for (auto count : distance_counts) {
      if (count > max_count) {
        max_count = count;
      }
      if (count < min_count) {
        min_count = count;
      }
      sum_counts += count;
    }
    double avg_count = distance_counts.empty()
                           ? 0.0
                           : static_cast<double>(sum_counts) /
                                 static_cast<double>(distance_counts.size());

    tsmessage() << "min distance calculation = " << min_count << " ("
                << fmt_double(100.0 * min_count / n_points)
                << "%) of reference data\n";
    tsmessage() << "max distance calculation = " << max_count << " ("
                << fmt_double(100.0 * max_count / n_points)
                << "%) of reference data\n";
    tsmessage() << "avg distance calculation = " << std::lround(avg_count)
                << " (" << fmt_double(100.0 * avg_count / n_points)
                << "%) of reference data\n";
  }

  tdoann::sort_heap(nn_heap, n_threads, progress, executor);
  if (!options.return_distances) {
    return heap_indices_to_r(nn_heap);
  }
  return sorted_heap_to_r(nn_heap);
}

template <typename Out, typename Idx, typename CalculateFour = std::nullptr_t,
          typename PrepareTraversal = std::nullptr_t>
RObject nn_query_impl(const tdoann::BaseDistance<Out, Idx> &distance,
                      const tdoann::SparseAdjacency<Idx> &search_graph,
                      const IntegerMatrix &nn_idx, const NumericMatrix &nn_dist,
                      const QueryOptions &options,
                      const CalculateFour &calculate_four = nullptr,
                      const PrepareTraversal &prepare_traversal = nullptr) {
  auto traverse = [&](auto &heap, auto budget, auto &counts, auto &progress,
                      const auto &executor) {
    if constexpr (!std::is_same_v<PrepareTraversal, std::nullptr_t>) {
      prepare_traversal();
    }
    tdoann::nn_query(search_graph, heap, distance, options.epsilon, budget,
                     counts, options.n_threads, progress, executor,
                     calculate_four);
  };
  return query_with_traversal(distance, search_graph, nn_idx, nn_dist, options,
                              traverse);
}

template <typename Out, typename Idx, typename CalculateFour = std::nullptr_t,
          typename PrepareTraversal = std::nullptr_t>
RObject nn_query_impl(const tdoann::BaseDistance<Out, Idx> &distance,
                      const List &graph, const IntegerMatrix &nn_idx,
                      const NumericMatrix &nn_dist, const QueryOptions &options,
                      const CalculateFour &calculate_four = nullptr,
                      const PrepareTraversal &prepare_traversal = nullptr) {
  return nn_query_impl(distance, r_to_sparse_graph<Out, Idx>(graph), nn_idx,
                       nn_dist, options, calculate_four, prepare_traversal);
}

template <rnndescent::DenseBatchMetric Metric, typename Graph>
RObject dense_query_four_impl(
    const tdoann::VectorDistance<RNN_DEFAULT_IN, RNN_DEFAULT_DIST,
                                 RNN_DEFAULT_IDX> &distance,
    const Graph &graph, const IntegerMatrix &nn_idx,
    const NumericMatrix &nn_dist, std::size_t dimension,
    const QueryOptions &options) {
  using Kernel =
      rnndescent::DenseDistanceFour<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX>;
  const auto *data = &*distance.get_x(0);
  auto calculate_four = [&](RNN_DEFAULT_IDX row,
                            const Kernel::Targets &targets) {
    return Kernel::run_from<Metric>(&*distance.get_y(row), data, dimension,
                                    targets);
  };
  return nn_query_impl(distance, graph, nn_idx, nn_dist, options,
                       calculate_four);
}

namespace {

using QueryDistance =
    tdoann::VectorDistance<RNN_DEFAULT_IN, RNN_DEFAULT_DIST, RNN_DEFAULT_IDX>;
using QueryKernel =
    rnndescent::DenseDistanceFour<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX>;
using EvaluateFour = decltype(&QueryKernel::run_from<
                              rnndescent::DenseBatchMetric::inner_product>);

struct SharedQueryFour {
  const QueryDistance &distance;
  const float *reference;
  std::size_t dimension;
  EvaluateFour evaluate;

  auto operator()(RNN_DEFAULT_IDX row,
                  const QueryKernel::Targets &targets) const
      -> QueryKernel::Distances {
    return evaluate(&*distance.get_y(row), reference, dimension, targets);
  }
};

// All candidates for a query share its center and norm. Keep the original
// coordinates for the forest and subtract both means in double precision.
class CorrelationQuery final : public tdoann::BaseDistance<float, uint32_t> {
  struct Moments {
    double mean;
    double norm;
  };

  struct ReferenceMean {
    std::atomic<double> value{std::numeric_limits<double>::quiet_NaN()};
  };

  using Iterator = QueryDistance::Iterator;
  Iterator reference;
  Iterator query;
  std::size_t n_reference;
  std::ptrdiff_t dimension;
  std::vector<Moments> queries;
  mutable std::vector<ReferenceMean> reference_means;

  // Use the same reduction order for whole batches and scalar remainders.
  template <std::size_t N>
  auto score(uint32_t row, const std::array<uint32_t, N> &targets) const
      -> std::array<float, N> {
    const auto x = query + row * dimension;
    const auto &q = queries[row];
    std::array<Iterator, N> ys;
    for (std::size_t lane = 0; lane < N; ++lane) {
      ys[lane] = reference + targets[lane] * dimension;
    }
    // Make the independent loads visible together for vectorization.
    const auto load = [&](std::ptrdiff_t j) {
      if constexpr (N == 1) {
        return std::array<float, 1>{ys[0][j]};
      } else {
        return QueryKernel::Distances{ys[0][j], ys[1][j], ys[2][j], ys[3][j]};
      }
    };
    // Each value stands alone. Concurrent misses can recompute the same
    // mean without waiting or changing the reduction order.
    std::array<double, N> means, norms{}, products{};
    bool ready = true;
    for (std::size_t lane = 0; lane < N; ++lane) {
      means[lane] =
          reference_means[targets[lane]].value.load(std::memory_order_relaxed);
      ready = ready && !std::isnan(means[lane]);
    }
    if (!ready) {
      means.fill(0);
      for (std::ptrdiff_t j = 0; j < dimension; ++j) {
        const auto values = load(j);
        for (std::size_t lane = 0; lane < N; ++lane) {
          means[lane] += values[lane];
        }
      }
      for (std::size_t lane = 0; lane < N; ++lane) {
        means[lane] /= static_cast<double>(dimension);
        reference_means[targets[lane]].value.store(means[lane],
                                                   std::memory_order_relaxed);
      }
    }
    for (std::ptrdiff_t j = 0; j < dimension; ++j) {
      const double dx = x[j] - q.mean;
      const auto values = load(j);
      for (std::size_t lane = 0; lane < N; ++lane) {
        const double dy = values[lane] - means[lane];
        norms[lane] += dy * dy;
        products[lane] += dx * dy;
      }
    }
    std::array<float, N> result;
    for (std::size_t lane = 0; lane < N; ++lane) {
      result[lane] = tdoann::same_finite_row(x, x + dimension, ys[lane])
                         ? 0
                         : static_cast<float>(tdoann::finish_correlation(
                               products[lane], q.norm, norms[lane]));
    }
    return result;
  }

public:
  CorrelationQuery(const QueryDistance &distance, std::size_t ndim)
      : reference(distance.get_x(0)), query(distance.get_y(0)),
        n_reference(distance.get_nx()),
        dimension(static_cast<std::ptrdiff_t>(ndim)),
        queries(distance.get_ny()), reference_means(n_reference) {
    auto x = query;
    for (auto &q : queries) {
      q.mean = std::accumulate(x, x + dimension, 0.0) /
               static_cast<double>(dimension);
      q.norm = 0;
      for (std::ptrdiff_t j = 0; j < dimension; ++j) {
        const auto dx = x[j] - q.mean;
        q.norm += dx * dx;
      }
      x += dimension;
    }
  }

  std::size_t get_nx() const override { return n_reference; }
  std::size_t get_ny() const override { return queries.size(); }

  float calculate(const uint32_t &i, const uint32_t &j) const override {
    return score<1>(j, {i})[0];
  }

  auto operator()(uint32_t row, const QueryKernel::Targets &targets) const
      -> QueryKernel::Distances {
    return score(row, targets);
  }
};

enum class QueryProductMetric {
  cosine,
  alternative_cosine,
  hellinger,
  alternative_hellinger
};

template <QueryProductMetric Metric>
auto query_product_four(const float *x, const float *data,
                        std::size_t dimension,
                        const QueryKernel::Targets &targets)
    -> QueryKernel::Distances {
  constexpr bool probability =
      Metric == QueryProductMetric::hellinger ||
      Metric == QueryProductMetric::alternative_hellinger;
  std::array<const float *, 4> ys;
  for (std::size_t lane = 0; lane < ys.size(); ++lane) {
    ys[lane] = data + dimension * targets[lane];
  }
  // Expose all four loads together so the lane arithmetic can vectorize.
  const auto load = [&](std::size_t j) {
    return QueryKernel::Distances{ys[0][j], ys[1][j], ys[2][j], ys[3][j]};
  };
  using Acc = std::conditional_t<probability, double, float>;
  // Accumulate the query norm once for all four candidates.
  Acc x_norm = 0;
  std::array<Acc, 4> y_norm{}, product{};
  for (std::size_t j = 0; j < dimension; ++j) {
    const Acc xj = x[j];
    const auto values = load(j);
    if constexpr (probability) {
      x_norm += xj;
      for (std::size_t lane = 0; lane < ys.size(); ++lane) {
        const Acc yj = values[lane];
        const Acc xy = xj * yj;
        y_norm[lane] += yj;
        // Weights are already nonnegative. Make that fact visible to the
        // optimizer so sqrt can run across lanes without a domain check.
        product[lane] += std::sqrt(std::abs(xy));
      }
    } else {
      x_norm += xj * xj;
      for (std::size_t lane = 0; lane < ys.size(); ++lane) {
        const Acc yj = values[lane];
        const Acc xy = xj * yj;
        y_norm[lane] += yj * yj;
        product[lane] += xy;
      }
    }
  }

  QueryKernel::Distances result{};
  for (std::size_t lane = 0; lane < ys.size(); ++lane) {
    if constexpr (Metric == QueryProductMetric::cosine) {
      if (tdoann::same_finite_row(x, x + dimension, ys[lane])) {
        result[lane] = 0;
        continue;
      }
    }
    const auto yn = y_norm[lane];
    const auto dot = product[lane];
    if constexpr (Metric == QueryProductMetric::cosine) {
      result[lane] = tdoann::retry_cosine_in_double(x_norm, yn)
                         ? static_cast<float>(tdoann::cosine<double>(
                               x, x + dimension, ys[lane]))
                         : tdoann::finish_cosine(dot, x_norm, yn);
    } else if constexpr (Metric == QueryProductMetric::alternative_cosine) {
      result[lane] = tdoann::finish_alternative_cosine(dot, x_norm, yn);
    } else {
      constexpr bool log = Metric == QueryProductMetric::alternative_hellinger;
      result[lane] = tdoann::finish_dense_hellinger<log, float>(
          x, x + dimension, ys[lane], dot, x_norm, yn);
    }
  }
  return result;
}

enum class QueryCoordinateMetric { bray_curtis, canberra, chebyshev };

template <QueryCoordinateMetric Metric>
auto query_coordinate_four(const float *x, const float *data,
                           std::size_t dimension,
                           const QueryKernel::Targets &targets)
    -> QueryKernel::Distances {
  std::array<const float *, 4> candidates;
  for (std::size_t lane = 0; lane < candidates.size(); ++lane) {
    candidates[lane] = data + dimension * targets[lane];
  }
  QueryKernel::Distances result{};
  QueryKernel::Distances denominator{};
  for (std::size_t j = 0; j < dimension; ++j) {
    const auto anchor = x[j];
    for (std::size_t lane = 0; lane < candidates.size(); ++lane) {
      const auto other = candidates[lane][j];
      const auto difference = std::abs(anchor - other);
      if constexpr (Metric == QueryCoordinateMetric::bray_curtis) {
        result[lane] += difference;
        denominator[lane] += std::abs(anchor + other);
      } else if constexpr (Metric == QueryCoordinateMetric::canberra) {
        const auto scale = std::abs(anchor) + std::abs(other);
        if (scale > 0) {
          result[lane] += difference / scale;
        }
      } else {
        result[lane] = std::max(result[lane], difference);
      }
    }
  }
  if constexpr (Metric == QueryCoordinateMetric::bray_curtis) {
    for (std::size_t lane = 0; lane < candidates.size(); ++lane) {
      result[lane] =
          denominator[lane] == 0 ? 0 : result[lane] / denominator[lane];
    }
  }
  return result;
}

auto shared_query_kernel(const std::string &metric) -> EvaluateFour {
  if (metric == "braycurtis") {
    return query_coordinate_four<QueryCoordinateMetric::bray_curtis>;
  }
  if (metric == "canberra") {
    return query_coordinate_four<QueryCoordinateMetric::canberra>;
  }
  if (metric == "chebyshev") {
    return query_coordinate_four<QueryCoordinateMetric::chebyshev>;
  }
  using Metric = rnndescent::DenseBatchMetric;
  if (metric == "cosine") {
    return query_product_four<QueryProductMetric::cosine>;
  }
  if (metric == "alternative-cosine") {
    return query_product_four<QueryProductMetric::alternative_cosine>;
  }
  if (metric == "hellinger") {
    return query_product_four<QueryProductMetric::hellinger>;
  }
  if (metric == "alternative-hellinger") {
    return query_product_four<QueryProductMetric::alternative_hellinger>;
  }
  if (metric == "manhattan") {
    return QueryKernel::run_from<Metric::manhattan>;
  }
  if (metric == "cosine-preprocess" || metric == "correlation-preprocess") {
    return QueryKernel::run_from<Metric::inner_product>;
  }
  if (metric == "dot") {
    return QueryKernel::run_from<Metric::dot>;
  }
  if (metric == "alternative-dot") {
    return QueryKernel::run_from<Metric::alternative_dot>;
  }
  return nullptr;
}

} // namespace

template <typename Graph>
RObject
dense_query_impl(const tdoann::VectorDistance<RNN_DEFAULT_IN, RNN_DEFAULT_DIST,
                                              RNN_DEFAULT_IDX> &distance,
                 const Graph &graph, const IntegerMatrix &nn_idx,
                 const NumericMatrix &nn_dist, const std::string &metric,
                 std::size_t dimension, const QueryOptions &options) {
  if (metric == "correlation") {
    const CorrelationQuery centered(distance, dimension);
    return nn_query_impl(centered, graph, nn_idx, nn_dist, options, centered);
  }
  if (metric == "sqeuclidean" && distance.get_nx() >= 4) {
    return dense_query_four_impl<
        rnndescent::DenseBatchMetric::squared_euclidean>(
        distance, graph, nn_idx, nn_dist, dimension, options);
  }
  if (const auto evaluate = shared_query_kernel(metric);
      evaluate && distance.get_nx() >= 4) {
    const SharedQueryFour calculate_four{distance, &*distance.get_x(0),
                                         dimension, evaluate};
    return nn_query_impl(distance, graph, nn_idx, nn_dist, options,
                         calculate_four);
  }
  return nn_query_impl(distance, graph, nn_idx, nn_dist, options);
}

namespace {

template <typename Index>
void check_prepared_query_shape(const Index &index, int ndim, uint32_t k) {
  if (static_cast<std::size_t>(ndim) != index.ndim) {
    Rcpp::stop("query must have the same number of features as the reference");
  }
  if (k == 0 || k > index.graph.n_points) {
    Rcpp::stop("k must be a single integer between 1 and " +
               std::to_string(index.graph.n_points));
  }
}

auto prepared_seed_distances(const List &seeds, SEXP convert_seed_distances)
    -> NumericMatrix {
  const NumericMatrix distances = seeds["dist"];
  if (convert_seed_distances == R_NilValue) {
    return distances;
  }
  // Match the ordinary path's conversion to the public metric and back.
  const Rcpp::Function convert(convert_seed_distances);
  auto converted = Rcpp::as<NumericMatrix>(convert(distances));
  if (converted.nrow() != distances.nrow() ||
      converted.ncol() != distances.ncol()) {
    Rcpp::stop("Converted seed distances must preserve their dimensions");
  }
  return converted;
}

template <typename Forest, typename Distance>
auto prepared_query_seeds(const Forest &forest, const Distance &distance,
                          uint32_t k, std::size_t n_threads, bool verbose,
                          SEXP convert_seed_distances)
    -> std::pair<IntegerMatrix, NumericMatrix> {
  constexpr bool sparse =
      std::is_same_v<Forest, rnndescent::PreparedSparseIndex::Forest>;
  rnndescent::ParallelIntRNGAdapter<RNN_DEFAULT_IDX, rnndescent::DQIntSampler>
      rng_provider;
  RParallelExecutor executor;
  RPProgress progress(verbose);
  auto search = [&](const auto &trees) {
    return tdoann::search_forest(trees, distance, k, rng_provider, true,
                                 n_threads, progress, executor,
                                 tdoann::grouped_queries_per_worker);
  };
  auto seed_heap = [&] {
    if constexpr (sparse) {
      return std::visit(search, forest);
    } else {
      return search(forest);
    }
  }();
  // Keep the sorted seed order and the ordinary query's distance conversion.
  const auto seeds = heap_to_r(seed_heap);
  const IntegerMatrix indices = seeds["idx"];
  return {indices, prepared_seed_distances(seeds, convert_seed_distances)};
}

} // namespace

// [[Rcpp::export(rng = false)]]
RObject rnn_query_prepared(SEXP handle, const NumericMatrix &query, uint32_t k,
                           double epsilon, double max_search_fraction,
                           std::size_t n_threads, bool verbose,
                           SEXP convert_seed_distances, bool return_distances) {
  const auto &index =
      rnndescent::prepared_index<rnndescent::PreparedDenseIndex>(
          handle, rnndescent::prepared_index_tag());
  check_prepared_query_shape(index, query.nrow(), k);
  const Rcpp::RNGScope scope;
  rnndescent::PreparedIndexQuery distance(index, query);
  const auto [indices, distances] = prepared_query_seeds(
      index.forest, distance, k, n_threads, verbose, convert_seed_distances);
  const QueryOptions options{epsilon,          max_search_fraction,
                             n_threads,        verbose,
                             return_distances, RandomFill::shuffle_prefix};
  if (index.compact_reference) {
    auto traverse = [&](auto &heap, auto budget, auto &counts, auto &progress,
                        const auto &executor) {
      rnndescent::compact::traverse(heap, distance, *index.compact_reference,
                                    index.ndim, index.graph, epsilon, budget,
                                    counts, n_threads, progress, executor);
    };
    return query_with_traversal(distance, index.graph, indices, distances,
                                options, traverse);
  }
  return dense_query_impl(distance, index.graph, indices, distances,
                          index.metric, index.ndim, options);
}

// [[Rcpp::export(rng = false)]]
RObject rnn_query_prepared_sparse(
    SEXP handle, const IntegerVector &query_ind, const IntegerVector &query_ptr,
    const NumericVector &query_data, int ndim, uint32_t k, double epsilon,
    double max_search_fraction, std::size_t n_threads, bool verbose,
    SEXP convert_seed_distances, bool return_distances) {
  using Index = rnndescent::PreparedSparseIndex;
  const auto &index = rnndescent::prepared_index<Index>(
      handle, rnndescent::prepared_sparse_index_tag());
  check_prepared_query_shape(index, ndim, k);
  rnndescent::check_sparse_storage(query_ind, query_ptr, query_data.size(),
                                   ndim);
  const Rcpp::RNGScope scope;
  rnndescent::PreparedSparseQuery distance(index, query_ind, query_ptr,
                                           query_data);
  const auto [indices, distances] = prepared_query_seeds(
      index.forest, distance, k, n_threads, verbose, convert_seed_distances);
  // Switch the query-local kernel after seeding and random fill.
  const auto prepare_traversal = [&] { distance.prepare_traversal(); };
  return nn_query_impl(
      distance, index.graph, indices, distances,
      {epsilon, max_search_fraction, n_threads, verbose, return_distances},
      nullptr, prepare_traversal);
}

namespace {
using BinaryScore =
    tdoann::BinaryDistanceFunc<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX>;
auto binary_query_fill(BinaryScore score) -> RandomFill {
  return score == tdoann::bjaccard<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX> ||
                 score == tdoann::balternative_jaccard<RNN_DEFAULT_DIST,
                                                       RNN_DEFAULT_IDX>
             ? RandomFill::sample_k
             : RandomFill::permutation;
}
} // namespace

// [[Rcpp::export(rng = false)]]
RObject rnn_query_prepared_logical(SEXP handle, const LogicalMatrix &query,
                                   uint32_t k, double epsilon,
                                   double max_search_fraction,
                                   std::size_t n_threads, bool verbose,
                                   SEXP convert_seed_distances,
                                   bool return_distances) {
  using Index = rnndescent::PreparedLogicalIndex;
  const auto &index = rnndescent::prepared_index<Index>(
      handle, rnndescent::prepared_logical_index_tag());
  check_prepared_query_shape(index, query.nrow(), k);
  const Rcpp::RNGScope scope;
  rnndescent::PreparedLogicalQuery distance(index, query);
  const auto [indices, distances] = prepared_query_seeds(
      index.forest, distance, k, n_threads, verbose, convert_seed_distances);
  return nn_query_impl(distance, index.graph, indices, distances,
                       {epsilon, max_search_fraction, n_threads, verbose,
                        return_distances, binary_query_fill(index.calculate)});
}

// The nested native search calls manage RNG state themselves.
// [[Rcpp::export(rng = false)]]
SEXP rnn_with_prepared_query(Rcpp::Function search) {
  PreparedQuery distance;
  Rcpp::XPtr<PreparedQuery> handle(&distance, false, prepared_query_tag());
  // Clear the handle before the owning stack frame goes away, including on
  // error.
  struct ClearHandle {
    SEXP ptr;
    ~ClearHandle() { R_ClearExternalPtr(ptr); }
  } clear{handle};
  return search(handle);
}

// [[Rcpp::export]]
RObject rnn_query(const NumericMatrix &reference,
                  const List &reference_graph_list, const NumericMatrix &query,
                  const IntegerMatrix &nn_idx, const NumericMatrix &nn_dist,
                  const std::string &metric, double epsilon,
                  double max_search_fraction, std::size_t n_threads,
                  bool verbose, bool return_distances,
                  bool check_reference_during_copy = false,
                  SEXP prepared_query = R_NilValue) {
  auto distance_ptr = take_prepared_query(prepared_query);
  if (!distance_ptr) {
    distance_ptr = create_query_vector_distance(reference, query, metric,
                                                check_reference_during_copy);
  }
  using Distance =
      tdoann::VectorDistance<RNN_DEFAULT_IN, RNN_DEFAULT_DIST, RNN_DEFAULT_IDX>;
  return dense_query_impl(
      dynamic_cast<const Distance &>(*distance_ptr), reference_graph_list,
      nn_idx, nn_dist, metric, reference.nrow(),
      {epsilon, max_search_fraction, n_threads, verbose, return_distances});
}

// [[Rcpp::export]]
RObject rnn_logical_query(
    const LogicalMatrix &reference, const List &reference_graph_list,
    const LogicalMatrix &query, const IntegerMatrix &nn_idx,
    const NumericMatrix &nn_dist, const std::string &metric, double epsilon,
    double max_search_fraction, std::size_t n_threads, bool verbose,
    bool return_distances, SEXP prepared_query = R_NilValue) {
  auto distance_ptr = take_prepared_query(prepared_query);
  if (!distance_ptr) {
    distance_ptr = create_query_distance(reference, query, metric);
  }
  return nn_query_impl(
      *distance_ptr, reference_graph_list, nn_idx, nn_dist,
      {epsilon, max_search_fraction, n_threads, verbose, return_distances,
       binary_query_fill(
           find_packed_distance_func<RNN_DEFAULT_DIST, RNN_DEFAULT_IDX>(
               metric))});
}

// [[Rcpp::export]]
RObject
rnn_sparse_query(const IntegerVector &ref_ind, const IntegerVector &ref_ptr,
                 const NumericVector &ref_data, const IntegerVector &query_ind,
                 const IntegerVector &query_ptr,
                 const NumericVector &query_data, std::size_t ndim,
                 const List &reference_graph_list, const IntegerMatrix &nn_idx,
                 const NumericMatrix &nn_dist, const std::string &metric,
                 double epsilon, double max_search_fraction,
                 std::size_t n_threads, bool verbose, bool return_distances,
                 SEXP prepared_query = R_NilValue) {
  auto distance_ptr = take_prepared_query(prepared_query);
  if (!distance_ptr) {
    distance_ptr =
        create_sparse_query_distance(ref_ind, ref_ptr, ref_data, query_ind,
                                     query_ptr, query_data, ndim, metric);
  }
  return nn_query_impl(
      *distance_ptr, reference_graph_list, nn_idx, nn_dist,
      {epsilon, max_search_fraction, n_threads, verbose, return_distances});
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers,modernize-use-trailing-return-type,readability-magic-numbers)
