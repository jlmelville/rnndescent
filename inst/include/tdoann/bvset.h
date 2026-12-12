// BSD 2-Clause License
//
// Copyright 2021 James Melville
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#ifndef TDOANN_BVSET_H
#define TDOANN_BVSET_H

#include "bitvec.h"
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tdoann {

inline auto create_set(std::size_t n_points) -> BitVec {
  const std::size_t n_bitsets = num_blocks_needed(n_points);
  return BitVec(n_bitsets);
}

template <typename T>
auto visited_position(const BitVec &table, T candidate, std::size_t n_points)
    -> std::pair<std::size_t, std::size_t> {
  const auto candidate_index = static_cast<std::size_t>(candidate);
  const auto block = candidate_index / BITVEC_BIT_WIDTH;
  if (candidate_index >= n_points || block >= table.size()) {
    throw std::out_of_range("Visited index exceeds graph bounds");
  }
  return {block, candidate_index % BITVEC_BIT_WIDTH};
}

// Two-argument callers know only the physical capacity. Graph searches
// supply the exact count to exclude padding in the last block.
template <typename T>
void mark_visited(
    BitVec &table, T candidate,
    std::size_t n_points = (std::numeric_limits<std::size_t>::max)()) {
  const auto position = visited_position(table, candidate, n_points);
  table[position.first].set(position.second);
}

template <typename T>
auto has_been_and_mark_visited(
    BitVec &table, T candidate,
    std::size_t n_points = (std::numeric_limits<std::size_t>::max)()) -> bool {
  const auto position = visited_position(table, candidate, n_points);
  auto &chunk = table[position.first];
  auto is_visited = chunk.test(position.second);
  chunk.set(position.second);
  return is_visited;
}

} // namespace tdoann

#endif // TDOANN_BVSET_H
