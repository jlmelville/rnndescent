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
#include <utility>
#include <vector>

#include "rnn_parallel.h"
#include "tdoann/distancebase.h"

namespace rnndescent {

inline bool uses_normalized_build_rows(const std::string &metric) {
  return metric == "correlation" || metric == "hellinger" ||
         metric == "alternative-hellinger";
}

// Own the float buffer previously used by the forest. A byte per row records
// zero mass (or zero centered norm), since two such rows have distance zero.
class NormalizedBuildDistance final
    : public tdoann::VectorDistance<float, float, uint32_t> {
  std::vector<float> rows;
  std::size_t ndim;
  std::vector<uint8_t> zero_norm;
  bool correlation;
  bool log_hellinger;

public:
  NormalizedBuildDistance(std::vector<float> data, std::size_t dimension,
                          const std::string &metric, std::size_t n_threads)
      : rows(std::move(data)), ndim(dimension), zero_norm(rows.size() / ndim),
        correlation(metric == "correlation"),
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
    if (i == j || (zero_norm[i] && zero_norm[j])) {
      return 0;
    }
    if (zero_norm[i] || zero_norm[j]) {
      return log_hellinger ? std::numeric_limits<float>::max() : 1.0f;
    }
    const auto row = get_x(i);
    // The dot product of identical normalized rows can round below one.
    if (correlation && std::equal(row, row + ndim, get_x(j))) {
      return 0;
    }
    const float dot = tdoann::sum_feature_products(row, row + ndim, get_x(j),
                                                   0.0f, std::multiplies<>{});
    const float similarity = std::clamp(dot, -1.0f, 1.0f);
    if (correlation) {
      return 1 - similarity;
    }
    // Below H = 0.01, subtracting a rounded affinity from one loses
    // precision. Use H^2 = ||sqrt(p) - sqrt(q)||^2 / 2 for these pairs.
    if (similarity > 0.9999f) {
      const float h2 =
          0.5f * tdoann::squared_euclidean<float>(row, row + ndim, get_x(j));
      return log_hellinger ? -std::log1p(-h2) / std::log(2.0f) : std::sqrt(h2);
    }
    return log_hellinger
               ? tdoann::finish_log_normalized_product(similarity, 1.0f, 1.0f)
               : tdoann::finish_hellinger(similarity, 1.0f, 1.0f);
  }

private:
  bool normalize_row(float *row) const {
    auto *end = row + ndim;
    const double total = std::accumulate(row, end, 0.0);
    if (correlation) {
      const double mean = total / ndim;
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
        *row = static_cast<float>((*row - mean) * scale);
      }
    } else {
      if (total == 0) {
        return false;
      }
      const double scale = 1 / total;
      for (; row != end; ++row) {
        *row = static_cast<float>(std::sqrt(*row * scale));
      }
    }
    return true;
  }
};

} // namespace rnndescent

#endif // RNN_DISTANCE_NORMALIZED_H
