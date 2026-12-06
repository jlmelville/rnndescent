//  rnndescent -- An R package for nearest neighbor descent
//
//  Copyright (C) 2026 James Melville
//
//  This file is part of rnndescent and is distributed under the terms of the
//  GNU General Public License, version 3 or later.

#ifndef RNN_RPTREE_PACKED_H
#define RNN_RPTREE_PACKED_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include "tdoann/distance.h"
#include "tdoann/parallel.h"

namespace rnndescent::shared_forest {

struct PackedProjectionRow {
  static constexpr std::size_t width = tdoann::feature_sum_width;
  struct Entry {
    float value;
    uint16_t feature;
  };
  std::vector<Entry> entries;
  std::array<uint16_t, width> lane_ends{};

  // Keep the dense kernel's order within and across lanes, including the
  // Euclidean plane offset as the initial value of the final reduction.
  template <std::size_t N>
  std::array<float, N> project(const std::array<const float *, N> &normals,
                               std::array<float, N> margins = {}) const {
    auto it = entries.begin();
    for (auto end : lane_ends) {
      std::array<float, N> sums{};
      for (const auto last = entries.begin() + end; it != last; ++it) {
        for (std::size_t k = 0; k < N; ++k) {
          if constexpr (N == 1) {
            sums[k] += std::multiplies<>{}(normals[k][it->feature], it->value);
          } else {
            sums[k] += it->value * normals[k][it->feature];
          }
        }
      }
      for (std::size_t k = 0; k < N; ++k) {
        margins[k] += sums[k];
      }
    }
    return margins;
  }

  float margin(const float *normal, float offset) const {
    return project<1>({normal}, {offset})[0];
  }

  auto four(const std::array<const float *, 4> &normals) const {
    return project(normals);
  }
};

inline std::vector<PackedProjectionRow>
pack_projection_rows(const std::vector<float> &data, std::size_t ndim,
                     std::size_t threads, const tdoann::Executor &executor) {
  constexpr auto width = PackedProjectionRow::width;
  if (ndim > std::numeric_limits<uint16_t>::max() || ndim % width != 0) {
    return {};
  }

  // An exact one-eighth cutoff. A dense matrix can be ruled out early.
  const auto limit = data.size() / 8;
  std::size_t nonzeros = 0;
  constexpr std::size_t block = 4096;
  for (std::size_t first = 0; first < data.size(); first += block) {
    const auto last = std::min(first + block, data.size());
    bool unsafe = false;
    for (auto i = first; i < last; ++i) {
      nonzeros += data[i] != 0;
      // A nonfinite plane coordinate would make even 0 * normal significant.
      unsafe |= !(std::abs(data[i]) <= std::numeric_limits<float>::max() / 2);
    }
    if (nonzeros > limit || unsafe) {
      return {};
    }
  }

  std::vector<PackedProjectionRow> rows(data.size() / ndim);
  executor.parallel_for(
      0, rows.size(),
      [&](std::size_t first, std::size_t last) {
        for (auto i = first; i < last; ++i) {
          auto &row = rows[i];
          const auto *x = data.data() + i * ndim;
          row.entries.reserve(
              std::count_if(x, x + ndim, [](float v) { return v != 0; }));
          for (std::size_t lane = 0; lane < width; ++lane) {
            for (auto j = lane; j < ndim; j += width) {
              if (x[j] != 0) {
                row.entries.push_back({x[j], static_cast<uint16_t>(j)});
              }
            }
            row.lane_ends[lane] = static_cast<uint16_t>(row.entries.size());
          }
        }
      },
      threads, 32);
  return rows;
}

} // namespace rnndescent::shared_forest

#endif // RNN_RPTREE_PACKED_H
