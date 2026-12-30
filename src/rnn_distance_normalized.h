//  rnndescent -- An R package for nearest neighbor descent
//
//  Copyright (C) 2026 James Melville
//
//  This file is part of rnndescent and is distributed under the terms of the
//  GNU General Public License, version 3 or later.

#ifndef RNN_DISTANCE_NORMALIZED_H
#define RNN_DISTANCE_NORMALIZED_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "rnn_parallel.h"
#include "tdoann/distancebase.h"

namespace rnndescent {

inline bool uses_normalized_build_rows(const std::string &metric) {
  return metric == "correlation" || metric == "hellinger" ||
         metric == "alternative-hellinger";
}

// Forest builds reuse the original float buffer. Exhaustive search keeps
// normalized coordinates in double to match the raw graph scores.
template <typename T>
class NormalizedDistance final
    : public tdoann::VectorDistance<T, float, uint32_t> {
  using Iterator = typename std::vector<T>::const_iterator;
  std::vector<T> rows;
  std::size_t ndim;
  std::vector<uint8_t> zero_norm;
  bool correlation;
  bool log_hellinger;

public:
  NormalizedDistance(std::vector<float> data, std::size_t dimension,
                     const std::string &metric, std::size_t n_threads)
      : rows(storage(std::move(data))), ndim(dimension),
        zero_norm(rows.size() / ndim), correlation(metric == "correlation"),
        log_hellinger(metric == "alternative-hellinger") {
    RParallelExecutor{}.parallel_for(
        0, zero_norm.size(),
        [&](std::size_t first, std::size_t last) {
          for (auto i = first; i < last; ++i) {
            zero_norm[i] = !normalize_row(rows.data() + i * ndim);
          }
        },
        n_threads, 32);
  }

  std::size_t get_nx() const override { return zero_norm.size(); }
  std::size_t get_ny() const override { return get_nx(); }
  Iterator get_x(uint32_t i) const override { return rows.begin() + i * ndim; }
  Iterator get_y(uint32_t i) const override { return get_x(i); }

  float calculate(const uint32_t &i, const uint32_t &j) const override {
    // A self comparison is zero only if the input survived float conversion.
    return between(i, *this, j);
  }

  float between(uint32_t i, const NormalizedDistance &query, uint32_t j) const {
    if (zero_norm[i] || query.zero_norm[j]) {
      if (zero_norm[i] && query.zero_norm[j]) {
        return 0;
      }
      return log_hellinger ? std::numeric_limits<float>::max() : 1.0f;
    }
    const auto row = get_x(i);
    const auto other = query.get_x(j);
    // Half the squared separation gives 1 - r for centered unit vectors
    // and H^2 for probability roots. Subtracting a rounded dot product
    // from one can erase small differences or even penalize a duplicate.
    const T separation =
        T{0.5} * tdoann::squared_euclidean<T>(row, row + ndim, other);
    if (correlation) {
      return static_cast<float>(std::min(separation, T{2}));
    }
    const T h2 = separation;
    if (h2 < 1 - tdoann::small_hellinger_squared) {
      if (!log_hellinger) {
        return static_cast<float>(std::sqrt(h2));
      }
      return static_cast<float>(h2 < tdoann::small_hellinger_squared
                                    ? -std::log1p(-h2) / std::log(T{2})
                                    : -std::log2(T{1} - h2));
    }
    // Near disjoint support, rounding H^2 to one loses the log score.
    const T dot = tdoann::sum_feature_products(row, row + ndim, other, T{0},
                                               std::multiplies<>{});
    if (dot == 0) {
      return log_hellinger ? std::numeric_limits<float>::max() : 1.0f;
    }
    return static_cast<float>(log_hellinger ? -std::log2(dot)
                                            : std::sqrt(T{1} - dot));
  }

private:
  static std::vector<T> storage(std::vector<float> data) {
    if constexpr (std::is_same_v<T, float>) {
      return data;
    } else {
      return {data.begin(), data.end()};
    }
  }

  bool normalize_row(T *row) const {
    auto *end = row + ndim;
    const double total = std::accumulate(row, end, 0.0);
    if (correlation) {
      const double mean = total / static_cast<double>(ndim);
      double norm2 = 0;
      for (auto it = row; it != end; ++it) {
        const double centered = *it - mean;
        norm2 += centered * centered;
      }
      if (norm2 == 0) {
        return false;
      }
      const double scale = 1 / std::sqrt(norm2);
      for (; row != end; ++row) {
        *row = static_cast<T>((*row - mean) * scale);
      }
    } else {
      if (total == 0) {
        return false;
      }
      for (; row != end; ++row) {
        *row = static_cast<T>(std::sqrt(*row / total));
      }
    }
    return true;
  }
};

using NormalizedBuildDistance = NormalizedDistance<float>;
using NormalizedSelfDistance = NormalizedDistance<double>;

class NormalizedQueryDistance final
    : public tdoann::BaseDistance<float, uint32_t> {
  NormalizedSelfDistance reference_rows;
  NormalizedSelfDistance query_rows;

public:
  NormalizedQueryDistance(std::vector<float> reference,
                          std::vector<float> query, std::size_t dimension,
                          const std::string &metric, std::size_t n_threads)
      : reference_rows(std::move(reference), dimension, metric, n_threads),
        query_rows(std::move(query), dimension, metric, n_threads) {}

  std::size_t get_nx() const override { return reference_rows.get_nx(); }
  std::size_t get_ny() const override { return query_rows.get_nx(); }
  float calculate(const uint32_t &i, const uint32_t &j) const override {
    return reference_rows.between(i, query_rows, j);
  }
};

} // namespace rnndescent

#endif // RNN_DISTANCE_NORMALIZED_H
