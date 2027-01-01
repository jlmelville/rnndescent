//  rnndescent -- An R package for nearest neighbor descent
//  This file is part of rnndescent and is distributed under the terms of the
//  GNU General Public License, version 3 or later.

#ifndef RNN_LEAF_COVERAGE_H
#define RNN_LEAF_COVERAGE_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace rnndescent {

// Each complete leaf join offered every distinct pair to both endpoints.
// At the same score, a later offer is either a duplicate or cannot beat the
// current cutoff. This assumes strict acceptance and nonincreasing cutoffs.
class LeafCoverage {
  using Label = std::uint16_t;
  static constexpr std::size_t block = 8;

  std::size_t stride;
  std::vector<Label> labels;

  explicit LeafCoverage(std::size_t stride) : stride(stride) {}

public:
  // The packed leaf rows for each tree must partition the observations.
  // Return no coverage if we cannot prove or represent the partition.
  template <typename Idx>
  static auto from_leaves(const std::vector<Idx> &leaves, std::size_t width,
                          std::size_t rows, std::size_t trees)
      -> std::optional<LeafCoverage> {
    if (!width || !rows || !trees || leaves.size() % width ||
        rows > leaves.size() / trees ||
        trees > std::numeric_limits<std::size_t>::max() - (block - 1)) {
      return std::nullopt;
    }
    // At least one tree needs this zero-based label, even with perfectly
    // balanced leaf counts. Check individual trees during validation below.
    const auto n_leaves = leaves.size() / width;
    if ((n_leaves - 1) / trees > std::numeric_limits<Label>::max()) {
      return std::nullopt;
    }
    const auto stride = (trees + block - 1) / block * block;
    LeafCoverage result(stride);
    if (rows > result.labels.max_size() / stride) {
      return std::nullopt;
    }
    result.labels.resize(rows * stride);
    std::vector<std::size_t> seen(rows);
    std::size_t tree = 0, leaf = 0, assigned = 0;
    for (std::size_t start = 0; start < leaves.size(); start += width) {
      if (tree == trees || leaf > std::numeric_limits<Label>::max()) {
        return std::nullopt;
      }
      bool padding = false;
      for (std::size_t j = 0; j < width; ++j) {
        const auto id = leaves[start + j];
        if (id == static_cast<Idx>(-1)) {
          padding = true;
          continue;
        }
        if (padding || id >= rows || seen[id] == tree + 1) {
          return std::nullopt;
        }
        seen[id] = tree + 1;
        result.labels[id * stride + tree] = static_cast<Label>(leaf);
        ++assigned;
      }
      ++leaf;
      if (assigned == rows) {
        ++tree;
        leaf = assigned = 0;
      }
    }
    if (tree != trees) {
      return std::nullopt;
    }

    // Repeat the first tree to fill the last block. A common sentinel would
    // incorrectly make every pair look covered.
    if (stride != trees) {
      for (std::size_t i = 0; i < rows; ++i) {
        auto *row = result.labels.data() + i * stride;
        std::fill(row + trees, row + stride, row[0]);
      }
    }
    return result;
  }

  auto compared(std::size_t p, std::size_t q) const -> bool {
    if (p == q) {
      return false;
    }
    const auto *a = labels.data() + p * stride;
    const auto *b = labels.data() + q * stride;
    Label found = 0;
    for (std::size_t j = 0; j < stride; j += block) {
      for (std::size_t d = 0; d < block; ++d) {
        found |= static_cast<Label>(a[j + d] == b[j + d]);
      }
    }
    return found != 0;
  }
};

} // namespace rnndescent
#endif // RNN_LEAF_COVERAGE_H
