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

// NOLINTBEGIN(modernize-use-trailing-return-type)

#include <cmath>
#include <cstddef>
#include <vector>

#include <Rcpp.h>

#include "rnn_util.h"

using Rcpp::IntegerMatrix;
using Rcpp::IntegerVector;

// [[Rcpp::export]]
IntegerVector rnn_reverse_nbr_size(const IntegerMatrix &nn_idx, double nnbrs,
                                   double len, bool include_self = false) {
  if (nnbrs < 1 || nnbrs > nn_idx.ncol() || nnbrs != std::floor(nnbrs)) {
    Rcpp::stop("Invalid number of neighbor columns");
  }
  if (len < 0 || len > RNND_MAX_IDX || len != std::floor(len)) {
    Rcpp::stop("Invalid length for neighbor counts");
  }
  const std::size_t nobs = nn_idx.nrow();
  const auto width = static_cast<std::size_t>(nnbrs);
  std::vector<std::size_t> n_reverse(static_cast<std::size_t>(len));

  for (std::size_t i = 0; i < width; i++) {
    for (std::size_t j = 0; j < nobs; j++) {
      const auto raw_jnbr = nn_idx(j, i);
      if (raw_jnbr <= 0) {
        continue;
      }
      const auto jnbr = static_cast<std::size_t>(raw_jnbr - 1);
      if (jnbr >= n_reverse.size()) {
        Rcpp::stop("Neighbor index exceeds the length of the count vector");
      }
      if (jnbr == j && !include_self) {
        continue;
      }
      ++n_reverse[jnbr];
    }
  }

  return {n_reverse.begin(), n_reverse.end()};
}

// NOLINTEND(modernize-use-trailing-return-type)
