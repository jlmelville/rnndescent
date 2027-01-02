//  rnndescent -- An R package for nearest neighbor descent
//
//  Copyright (C) 2026 James Melville
//  This file is part of rnndescent and is distributed under the terms of the
//  GNU General Public License, version 3 or later.

#ifndef RNN_COMPACT_H
#define RNN_COMPACT_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "rnn_util.h"
#include "tdoann/distance.h"
#include "tdoann/distancebase.h"
#include "tdoann/heap.h"
#include "tdoann/nngraph.h"
#include "tdoann/parallel.h"
#include "tdoann/progressbase.h"
#include "tdoann/search.h"

namespace rnndescent {

// Only the graph walk uses 8-bit coordinates. The original float data
// determines the starting neighbors and the final distances and ordering.
namespace compact {
using Idx = RNN_DEFAULT_IDX;
using Out = RNN_DEFAULT_DIST;
using Heap = tdoann::NNHeap<Out, Idx>;
using Distance = tdoann::VectorDistance<RNN_DEFAULT_IN, Out, Idx>;

struct Codes {
  // Bound both the squared norms and dot products by the signed accumulator.
  static constexpr std::int32_t max_code =
      std::numeric_limits<std::int8_t>::max();
  static constexpr std::size_t max_features =
      std::numeric_limits<std::int32_t>::max() / (max_code * max_code);

  std::vector<std::int8_t> values;
  std::vector<float> inverse_norm;

  Codes(Distance::Iterator data, std::size_t rows, std::size_t ndim)
      : values(rows * ndim), inverse_norm(rows) {
    for (std::size_t row = 0; row < rows; ++row) {
      const auto *input = std::addressof(*data) + row * ndim;
      float largest = 0;
      for (std::size_t j = 0; j < ndim; ++j) {
        if (!std::isfinite(input[j])) {
          throw std::invalid_argument(
              "Compact search needs finite float coordinates");
        }
        largest = std::max(largest, std::abs(input[j]));
      }
      if (largest == 0) {
        continue;
      }
      const double scale = static_cast<double>(max_code) / largest;
      std::int32_t sum = 0;
      for (std::size_t j = 0; j < ndim; ++j) {
        const auto q = static_cast<std::int32_t>(std::lround(input[j] * scale));
        values[row * ndim + j] = static_cast<std::int8_t>(q);
        sum += q * q;
      }
      inverse_norm[row] = 1.0f / std::sqrt(static_cast<float>(sum));
    }
  }
};

class ByteDistance final : public tdoann::BaseDistance<Out, Idx> {
  const Codes &reference;
  std::size_t ndim;
  Codes queries;

public:
  ByteDistance(const Codes &reference, std::size_t ndim, const Distance &exact)
      : reference(reference), ndim(ndim),
        queries(exact.get_y(0), exact.get_ny(), ndim) {}

  std::size_t get_nx() const override { return reference.inverse_norm.size(); }
  std::size_t get_ny() const override { return queries.inverse_norm.size(); }

  Out calculate(const Idx &ref, const Idx &query) const override {
    const auto rx = reference.inverse_norm[ref];
    const auto ry = queries.inverse_norm[query];
    if (rx == 0 || ry == 0) {
      return rx == ry ? 0 : 1;
    }
    const auto *x = reference.values.data() + ref * ndim;
    const auto *y = queries.values.data() + query * ndim;
    std::int32_t dot = 0;
    std::size_t j = 0;
    for (; j + 16 <= ndim; j += 16) {
      std::int32_t block = 0;
      for (std::size_t h = 0; h < 16; ++h) {
        block += static_cast<std::int32_t>(x[j + h]) * y[j + h];
      }
      dot += block;
    }
    for (; j < ndim; ++j) {
      dot += static_cast<std::int32_t>(x[j]) * y[j];
    }
    return tdoann::finish_inner_product(static_cast<float>(dot) * rx * ry);
  }
};

inline void traverse(Heap &result, const Distance &exact, const Codes &codes,
                     std::size_t ndim,
                     const tdoann::SparseAdjacency<Idx> &graph, double epsilon,
                     std::size_t budget, std::vector<std::size_t> &counts,
                     std::size_t n_threads, tdoann::ProgressBase &progress,
                     const tdoann::Executor &executor) {
  if (budget == 0 || result.n_points == 0) {
    return;
  }
  const ByteDistance proxy(codes, ndim, exact);
  // Start with the same k neighbors as ordinary search. Allow one extra
  // place per eight neighbors for traversal and one per three for reranking.
  const auto k = result.n_nbrs;
  const auto n = static_cast<Idx>(graph.n_points);
  const auto widen = [k, n](Idx divisor) {
    return k + std::min(n - k, (k - 1) / divisor + 1);
  };
  Heap candidates(result.n_points, widen(8));
  for (Idx row = 0; row < result.n_points; ++row) {
    for (Idx j = 0; j < result.n_nbrs; ++j) {
      candidates.unchecked_push(row, result.distance(row, j),
                                result.index(row, j));
    }
  }

  // Track only evicted/rejected IDs. They never change the walk or its budget.
  Heap extra(result.n_points, widen(3) - candidates.n_nbrs);
  if (extra.n_nbrs > 0) {
    auto discarded = [&](Idx row, Idx id, Out score) {
      if (id != Heap::npos() && extra.accepts(row, score)) {
        extra.unchecked_push(row, score, id);
      }
    };
    tdoann::nn_query(graph, candidates, proxy, epsilon, budget, counts,
                     n_threads, progress, executor, nullptr, discarded);
  } else {
    tdoann::nn_query(graph, candidates, proxy, epsilon, budget, counts,
                     n_threads, progress, executor);
  }

  result = Heap(candidates.n_points, result.n_nbrs);
  auto rerank = [&](std::size_t begin, std::size_t end) {
    for (std::size_t row = begin; row < end; ++row) {
      for (const Heap *heap : {&candidates, &extra}) {
        for (Idx j = 0; j < heap->n_nbrs; ++j) {
          const auto id = heap->index(row, j);
          if (id != Heap::npos()) {
            result.checked_push(row, exact.calculate(id, row), id);
          }
        }
      }
    }
  };
  const tdoann::ExecutionParams params{100 *
                                       std::max<std::size_t>(1, n_threads)};
  tdoann::dispatch_work(rerank, result.n_points, n_threads, params, progress,
                        executor);
}

} // namespace compact
} // namespace rnndescent

#endif // RNN_COMPACT_H
