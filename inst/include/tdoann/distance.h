// BSD 2-Clause License
//
// Copyright 2019 James Melville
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

#ifndef TDOANN_DISTANCE_H
#define TDOANN_DISTANCE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

// NOLINTBEGIN(readability-identifier-length)

namespace tdoann {

// distance functions

// functions are organized alphabetically, requiring forward declaration

template <typename Out>
inline constexpr Out pi_v =
    static_cast<Out>(3.141592653589793238462643383279502884L);

template <typename Out, typename It>
Out squared_euclidean(const It xbegin, const It xend, const It ybegin);
template <typename Out, typename It>
std::vector<Out> rankdata(It begin, It end);

template <typename Out, typename It>
Out bray_curtis(const It xbegin, const It xend, const It ybegin) {
  Out numerator = 0;
  Out denominator = 0;

  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    numerator += std::abs(*xit - *yit);
    denominator += std::abs(*xit + *yit);
  }

  if (denominator == 0) {
    return 0;
  }
  return numerator / denominator;
}

template <typename Out, typename It>
Out canberra(const It xbegin, const It xend, const It ybegin) {
  Out result = 0;
  for (auto xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    const auto xi = *xit;
    const auto yi = *yit;
    const auto denominator = std::abs(xi) + std::abs(yi);

    if (denominator > 0) {
      result += std::abs(xi - yi) / static_cast<Out>(denominator);
    }
  }
  return result;
}

template <typename Out, typename It>
Out chebyshev(const It xbegin, const It xend, const It ybegin) {
  Out result = 0;
  for (auto xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    result = std::max(result, std::abs(*xit - *yit));
  }
  return result;
}

template <typename It> bool same_finite_row(It x, It end, It y) {
  if (x == end) {
    return true;
  }
  // Check both ends before scanning a potentially long common prefix.
  const auto last = std::distance(x, end) - 1;
  if (*x != *y || *std::next(x, last) != *std::next(y, last)) {
    return false;
  }
  // Distinct coordinates can both overflow to the same infinity on
  // conversion to float. Only matching rows need the finiteness check.
  return std::equal(x, end, y) &&
         std::all_of(x, end, [](auto value) { return std::isfinite(value); });
}

// Compare before dividing so ordinary pairs need no checks on the quotient.
// Leave nonfinite arithmetic visible to callers.
template <typename Out> Out angular_distance(Out product, Out denominator) {
  if (std::abs(product) > denominator && std::isfinite(product)) {
    return product > 0 ? 0 : 2;
  }
  return 1 - product / denominator;
}

// Scalar and batched kernels use the same zero-norm and rounding rules.
template <typename Out>
Out finish_correlation(Out product, Out norm_x, Out norm_y) {
  if (norm_x == 0 || norm_y == 0) {
    return norm_x == norm_y ? 0 : 1;
  }
  return angular_distance(product, std::sqrt(norm_x) * std::sqrt(norm_y));
}

template <typename Out> Out finish_cosine(Out product, Out norm_x, Out norm_y) {
  return finish_correlation(product, norm_x, norm_y);
}

template <typename Out>
Out finish_log_normalized_product(Out product, Out norm_x, Out norm_y) {
  if (norm_x == 0 && norm_y == 0) {
    return 0;
  }
  if (norm_x == 0 || norm_y == 0 || product <= 0) {
    return std::numeric_limits<Out>::max();
  }
  return std::log2(std::sqrt(norm_x * norm_y) / product);
}

template <typename Out>
Out finish_alternative_cosine(Out product, Out norm_x, Out norm_y) {
  return std::max(finish_log_normalized_product(product, norm_x, norm_y),
                  Out{0});
}

template <typename Out, typename It>
Out correlation(const It xbegin, const It xend, const It ybegin) {
  if (same_finite_row(xbegin, xend, ybegin)) {
    return 0;
  }
  // A mean between adjacent floats must survive the subtraction too.
  double xmu = 0;
  double ymu = 0;
  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    xmu += *xit;
    ymu += *yit;
  }
  const auto n = std::distance(xbegin, xend);
  xmu /= n;
  ymu /= n;

  double res = 0;
  double normx = 0;
  double normy = 0;
  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    double x = *xit - xmu;
    double y = *yit - ymu;
    res += x * y;
    normx += x * x;
    normy += y * y;
  }

  return static_cast<Out>(finish_correlation(res, normx, normy));
}

// A float sum of squares can be zero, subnormal or infinite for finite
// nonzero coordinates. Re-evaluate only those pairs on the original features.
inline bool retry_cosine_in_double(float norm_x, float norm_y) {
  return !std::isnormal(norm_x) || !std::isnormal(norm_y);
}

template <typename Out, typename It>
Out cosine(const It xbegin, const It xend, const It ybegin) {
  if (same_finite_row(xbegin, xend, ybegin)) {
    return 0;
  }
  Out result = 0;
  Out norm_x = 0;
  Out norm_y = 0;

  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    Out x = *xit;
    Out y = *yit;
    result += x * y;
    norm_x += x * x;
    norm_y += y * y;
  }

  if constexpr (std::is_same_v<Out, float>) {
    if (retry_cosine_in_double(norm_x, norm_y)) {
      return static_cast<float>(cosine<double>(xbegin, xend, ybegin));
    }
  }
  return finish_cosine(result, norm_x, norm_y);
}

template <typename Out, typename It>
Out alternative_cosine(const It xbegin, const It xend, const It ybegin) {
  Out result = 0;
  Out norm_x = 0;
  Out norm_y = 0;

  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    Out x = *xit;
    Out y = *yit;
    result += x * y;
    norm_x += x * x;
    norm_y += y * y;
  }

  return finish_alternative_cosine(result, norm_x, norm_y);
}

template <typename Out, typename It> Out dice(It xbegin, It xend, It ybegin) {
  std::size_t num_true_true = 0;
  std::size_t num_not_equal = 0;
  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    bool x_true = *xit != 0;
    bool y_true = *yit != 0;
    num_true_true += x_true && y_true;
    num_not_equal += x_true != y_true;
  }

  if (num_not_equal == 0) {
    return 0;
  }
  return num_not_equal / static_cast<Out>(2 * num_true_true + num_not_equal);
}

// Keep the scalar and batched dot-product kernels on the same distance scale.
template <typename Out> Out finish_inner_product(Out similarity) {
  return std::max(Out{1} - similarity, Out{0});
}

template <typename Out> Out finish_dot(Out similarity) {
  if (similarity <= 0) {
    return 1;
  }
  return finish_inner_product(similarity);
}

template <typename Out> Out finish_alternative_dot(Out similarity) {
  if (similarity <= 0) {
    return std::numeric_limits<Out>::max();
  }
  return std::max(-std::log2(similarity), Out{0});
}

template <typename Out, typename It>
Out dot(const It xbegin, const It xend, const It ybegin) {
  Out result = 0;
  for (auto xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    result += (*xit) * (*yit);
  }

  return finish_dot(result);
}

template <typename Out, typename It>
Out alternative_dot(const It xbegin, const It xend, const It ybegin) {
  Out result = 0;
  for (auto xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    result += (*xit) * (*yit);
  }

  return finish_alternative_dot(result);
}

template <typename Out, typename It>
Out euclidean(const It xbegin, const It xend, const It ybegin) {
  return std::sqrt(squared_euclidean<Out>(xbegin, xend, ybegin));
}

template <typename Out, typename It>
Out hamming(const It xbegin, const It xend, const It ybegin) {
  Out sum = 0;
  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    sum += *xit != *yit;
  }
  return sum / static_cast<Out>(std::distance(xbegin, xend));
}

template <typename Out, typename It>
Out haversine(const It xbegin, const It xend, const It ybegin) {
  static_cast<void>(xend);

  const Out lat1 = *xbegin;
  const Out lon1 = *(xbegin + 1);
  const Out lat2 = *ybegin;
  const Out lon2 = *(ybegin + 1);

  const Out sin_lat = std::sin(static_cast<Out>(0.5) * (lat1 - lat2));
  const Out sin_lon = std::sin(static_cast<Out>(0.5) * (lon1 - lon2));
  const Out a =
      sin_lat * sin_lat + std::cos(lat1) * std::cos(lat2) * sin_lon * sin_lon;
  const Out clamped = std::clamp(a, Out{0}, Out{1});
  return static_cast<Out>(2) * std::asin(std::sqrt(clamped));
}

// Below H = 0.01, resolve the separation using the original weights.
inline constexpr double small_hellinger_squared = 1e-4;

// Near equality the affinity can round to one even in double precision.
// Compute H^2 from the normalized roots only for those pairs.
template <bool Log, typename Out, typename SquaredDistance>
Out finish_hellinger(double product, double mass_x, double mass_y,
                     SquaredDistance squared_distance) {
  if (mass_x == 0 && mass_y == 0) {
    return 0;
  }
  if (product == 0) {
    return Log ? std::numeric_limits<Out>::max() : Out{1};
  }
  const double affinity = product / std::sqrt(mass_x * mass_y);
  if (affinity > 1 - small_hellinger_squared) {
    const double h2 = 0.5 * squared_distance();
    return static_cast<Out>(Log ? -std::log1p(-h2) / std::log(2.0)
                                : std::sqrt(h2));
  }
  return static_cast<Out>(Log ? -std::log2(affinity) : std::sqrt(1 - affinity));
}

inline double squared_root_difference(double x, double y, double mass_x,
                                      double mass_y) {
  const double diff = std::sqrt(x / mass_x) - std::sqrt(y / mass_y);
  return diff * diff;
}

template <bool Log, typename Out, typename It>
Out finish_dense_hellinger(It x, It end, It y, double product, double mass_x,
                           double mass_y) {
  return finish_hellinger<Log, Out>(product, mass_x, mass_y, [&] {
    double sum = 0;
    for (; x != end; ++x, ++y) {
      sum += squared_root_difference(*x, *y, mass_x, mass_y);
    }
    return sum;
  });
}

template <bool Log, typename Out, typename It>
Out hellinger_impl(const It xbegin, const It xend, const It ybegin) {
  // A double product covers the full range of finite float weights.
  double result = 0;
  double mass_x = 0;
  double mass_y = 0;
  for (auto xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    const double x = *xit;
    const double y = *yit;
    result += std::sqrt(x * y);
    mass_x += x;
    mass_y += y;
  }
  return finish_dense_hellinger<Log, Out>(xbegin, xend, ybegin, result, mass_x,
                                          mass_y);
}

template <typename Out, typename It>
Out hellinger(const It xbegin, const It xend, const It ybegin) {
  return hellinger_impl<false, Out>(xbegin, xend, ybegin);
}

template <typename Out, typename It>
Out alternative_hellinger(const It xbegin, const It xend, const It ybegin) {
  return hellinger_impl<true, Out>(xbegin, xend, ybegin);
}

template <typename Out, typename It>
Out inner_product(const It xbegin, const It xend, const It ybegin) {
  Out sum = 0;
  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    sum += *xit * *yit;
  }
  return finish_inner_product(sum);
}

template <typename Out, typename It>
Out jaccard(It xbegin, It xend, It ybegin) {
  std::size_t num_non_zero = 0;
  std::size_t num_equal = 0;
  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    bool x_true = *xit != 0;
    bool y_true = *yit != 0;
    num_non_zero += x_true || y_true;
    num_equal += x_true && y_true;
  }

  if (num_non_zero == 0) {
    return 0;
  }
  return static_cast<Out>(num_non_zero - num_equal) /
         static_cast<Out>(num_non_zero);
}

template <typename Out, typename It>
Out alternative_jaccard(It xbegin, It xend, It ybegin) {
  std::size_t num_non_zero = 0;
  std::size_t num_equal = 0;
  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    bool x_true = *xit != 0;
    bool y_true = *yit != 0;
    num_non_zero += x_true || y_true;
    num_equal += x_true && y_true;
  }

  if (num_non_zero == 0) {
    return 0;
  }
  if (num_equal == 0) {
    return std::numeric_limits<Out>::max();
  }
  return -std::log2(static_cast<Out>(num_equal) / num_non_zero);
}

template <typename Out, typename It>
Out jensen_shannon_divergence_impl(It xbegin, It xend, It ybegin,
                                   std::size_t ndim) {
  const std::size_t support_size = std::distance(xbegin, xend);
  Out l1_norm_x = 0;
  Out l1_norm_y = 0;

  for (std::size_t i = 0; i < support_size; ++i) {
    l1_norm_x += std::abs(*(xbegin + i));
    l1_norm_y += std::abs(*(ybegin + i));
  }

  constexpr Out EPS = std::numeric_limits<Out>::epsilon();
  l1_norm_x += EPS * ndim;
  l1_norm_y += EPS * ndim;

  Out result = 0.0;
  std::size_t common_zeros = ndim - support_size;
  for (std::size_t i = 0; i < support_size; ++i) {
    if (*(xbegin + i) == 0 && *(ybegin + i) == 0) {
      ++common_zeros;
      continue;
    }
    const Out xi = *(xbegin + i) + EPS;
    const Out yi = *(ybegin + i) + EPS;
    const Out xil1 = xi / l1_norm_x;
    const Out yil1 = yi / l1_norm_y;

    const Out m = 0.5 * (xil1 + yil1);

    result += 0.5 * xil1 * std::log(xil1 / m);
    result += 0.5 * yil1 * std::log(yil1 / m);
  }

  // Count common zeros in both representations to keep their rounding aligned.
  if (common_zeros > 0) {
    const Out pdf_x0 = EPS / l1_norm_x;
    const Out pdf_y0 = EPS / l1_norm_y;
    const Out m0 = 0.5 * (pdf_x0 + pdf_y0);
    Out zero_contribution = 0;
    zero_contribution += 0.5 * pdf_x0 * std::log(pdf_x0 / m0);
    zero_contribution += 0.5 * pdf_y0 * std::log(pdf_y0 / m0);
    result += common_zeros * zero_contribution;
  }

  return result;
}

template <typename Out, typename It>
Out jensen_shannon_divergence(It xbegin, It xend, It ybegin) {
  return jensen_shannon_divergence_impl<Out>(xbegin, xend, ybegin,
                                             std::distance(xbegin, xend));
}

template <typename Out, typename It>
Out kulsinski(It xbegin, It xend, It ybegin) {
  std::size_t num_true_true = 0;
  std::size_t num_not_equal = 0;
  std::size_t length = std::distance(xbegin, xend);
  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    bool x_true = *xit != 0;
    bool y_true = *yit != 0;
    num_true_true += (x_true && y_true);
    num_not_equal += (x_true != y_true);
  }

  if (num_not_equal == 0) {
    return 0;
  }
  return (num_not_equal - num_true_true + length) /
         static_cast<Out>(num_not_equal + length);
}

template <typename Out, typename It>
Out manhattan(const It xbegin, const It xend, const It ybegin) {
  Out sum = 0;
  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    sum += std::abs(*xit - *yit);
  }
  return sum;
}

template <typename Out, typename It>
Out matching(It xbegin, It xend, It ybegin) {
  std::size_t num_not_equal = 0;
  std::size_t length = std::distance(xbegin, xend);
  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    bool x_true = *xit != 0;
    bool y_true = *yit != 0;
    num_not_equal += x_true != y_true;
  }

  return num_not_equal / static_cast<Out>(length);
}

template <typename Out, typename It>
Out rogers_tanimoto(It xbegin, It xend, It ybegin) {
  std::size_t num_not_equal = 0;
  std::size_t length = std::distance(xbegin, xend);
  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    num_not_equal += (*xit != 0) != (*yit != 0);
  }

  return (2 * num_not_equal) / static_cast<Out>(length + num_not_equal);
}

template <typename Out, typename It>
Out russell_rao(It xbegin, It xend, It ybegin) {
  std::size_t num_true_true = 0;
  std::size_t num_x_nonzero = 0;
  std::size_t num_y_nonzero = 0;
  std::size_t length = std::distance(xbegin, xend);

  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    bool x_nonzero = *xit != 0;
    bool y_nonzero = *yit != 0;
    num_x_nonzero += x_nonzero;
    num_y_nonzero += y_nonzero;
    num_true_true += x_nonzero && y_nonzero;
  }

  if (num_true_true == num_x_nonzero && num_true_true == num_y_nonzero) {
    return 0;
  }
  return (length - num_true_true) / static_cast<Out>(length);
}

template <typename Out, typename It>
Out sokal_michener(It xbegin, It xend, It ybegin) {
  std::size_t num_not_equal = 0;
  std::size_t num_equal = 0;

  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    bool x_true = *xit != 0;
    bool y_true = *yit != 0;
    num_not_equal += (x_true != y_true);
    num_equal += (x_true == y_true);
  }

  // the same as (2.0 * num_not_equal) / (ndim + num_not_equal)
  // but avoid having to calculate ndim as std::difference(xbegin, xend);
  const auto nne2 = static_cast<Out>(num_not_equal + num_not_equal);
  return nne2 / (num_equal + nne2);
}

template <typename Out, typename It>
Out sokal_sneath(It xbegin, It xend, It ybegin) {
  std::size_t num_true_true = 0;
  std::size_t num_not_equal = 0;

  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    bool x_true = *xit != 0;
    bool y_true = *yit != 0;
    num_true_true += x_true && y_true;
    num_not_equal += x_true != y_true;
  }

  if (num_not_equal == 0) {
    return 0;
  }
  return num_not_equal / static_cast<Out>(0.5 * num_true_true + num_not_equal);
}

namespace detail {
template <typename Out, typename It>
std::vector<Out> spearman_ranks(It begin, It end) {
  // Summing many identical ranks in single precision can give a constant
  // row spurious variance. Its centered ranks are exactly zero.
  if (std::all_of(begin, end, [begin](auto x) { return x == *begin; })) {
    return std::vector<Out>(std::distance(begin, end), Out{0});
  }
  return rankdata<Out>(begin, end);
}
} // namespace detail

template <typename Out, typename It>
Out spearmanr(It xbegin, It xend, It ybegin) {
  auto x_rank = detail::spearman_ranks<Out>(xbegin, xend);
  auto y_rank =
      detail::spearman_ranks<Out>(ybegin, ybegin + std::distance(xbegin, xend));

  return correlation<Out>(x_rank.begin(), x_rank.end(), y_rank.begin());
}

inline constexpr int feature_sum_width = 8;

// Independent partial sums let ordinary C++ optimizers vectorize across
// features. Scalar and batched callers use the same reduction order.
template <typename Out, typename It, typename OtherIt, typename Product>
Out sum_feature_products(It x, It end, OtherIt y, Out initial,
                         Product product) {
  using Category = typename std::iterator_traits<It>::iterator_category;
  if constexpr (std::is_base_of_v<std::random_access_iterator_tag, Category>) {
    constexpr auto width = feature_sum_width;
    if (end - x >= width) {
      std::array<Out, width> sums{};
      do {
        for (auto &sum : sums) {
          sum += product(*x++, *y++);
        }
      } while (end - x >= width);
      initial = std::accumulate(sums.begin(), sums.end(), initial);
    }
  }
  for (; x != end; ++x, ++y) {
    initial += product(*x, *y);
  }
  return initial;
}

template <typename Out, typename It>
Out squared_euclidean(const It xbegin, const It xend, const It ybegin) {
  return sum_feature_products(xbegin, xend, ybegin, Out{0}, [](auto x, auto y) {
    const auto diff = x - y;
    return diff * diff;
  });
}

template <typename Out, typename It>
Out symmetric_kl_divergence_impl(It xbegin, It xend, It ybegin,
                                 std::size_t ndim) {
  const std::size_t support_size = std::distance(xbegin, xend);
  Out l1_norm_x = 0;
  Out l1_norm_y = 0;

  // First pass to calculate L1 norms
  for (std::size_t i = 0; i < support_size; ++i) {
    l1_norm_x += std::abs(*(xbegin + i));
    l1_norm_y += std::abs(*(ybegin + i));
  }

  constexpr auto EPS = std::numeric_limits<Out>::epsilon();
  l1_norm_x += EPS * ndim;
  l1_norm_y += EPS * ndim;

  Out result = 0;
  std::size_t common_zeros = ndim - support_size;
  for (std::size_t i = 0; i < support_size; ++i) {
    if (*(xbegin + i) == 0 && *(ybegin + i) == 0) {
      ++common_zeros;
      continue;
    }
    const auto xi = *(xbegin + i) + EPS;
    const auto yi = *(ybegin + i) + EPS;
    const auto pdf_xi = xi / l1_norm_x;
    const auto pdf_yi = yi / l1_norm_y;

    result += (pdf_xi - pdf_yi) * std::log(pdf_xi / pdf_yi);
  }

  // Count common zeros in both representations to keep their rounding aligned.
  if (common_zeros > 0) {
    const auto pdf_x0 = EPS / l1_norm_x;
    const auto pdf_y0 = EPS / l1_norm_y;
    const auto zero_contribution =
        (pdf_x0 - pdf_y0) * std::log(pdf_x0 / pdf_y0);
    result += common_zeros * zero_contribution;
  }

  return result;
}

template <typename Out, typename It>
Out symmetric_kl_divergence(It xbegin, It xend, It ybegin) {
  return symmetric_kl_divergence_impl<Out>(xbegin, xend, ybegin,
                                           std::distance(xbegin, xend));
}

template <typename Out, typename It>
Out true_angular(It xbegin, It xend, It ybegin) {
  Out result = 0;
  Out norm_x = 0;
  Out norm_y = 0;

  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    result += *xit * *yit;
    norm_x += *xit * *xit;
    norm_y += *yit * *yit;
  }

  if (norm_x == 0 && norm_y == 0) {
    return 0;
  }
  if (norm_x == 0 || norm_y == 0) {
    return Out{0.5};
  }
  result /= std::sqrt(norm_x) * std::sqrt(norm_y);
  result = std::clamp(result, Out{-1}, Out{1});
  return std::acos(result) / pi_v<Out>;
}

template <typename Out, typename It> Out tsss(It xbegin, It xend, It ybegin) {
  Out d_euc_squared = 0;
  Out d_cos = 0;
  Out norm_x = 0;
  Out norm_y = 0;

  for (auto xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    Out diff = *xit - *yit;
    d_euc_squared += diff * diff;
    d_cos += *xit * *yit;
    norm_x += *xit * *xit;
    norm_y += *yit * *yit;
  }

  if (norm_x == 0 || norm_y == 0) {
    return 0;
  }

  norm_x = std::sqrt(norm_x);
  norm_y = std::sqrt(norm_y);
  Out magnitude_difference = std::abs(norm_x - norm_y);
  d_cos /= norm_x * norm_y;
  // very real chance of d_cos being outside [-1, 1] range and causing acos
  // to give a NaN when comparing a point with itself
  d_cos = std::clamp(d_cos, Out{-1}, Out{1});
  Out theta =
      std::acos(d_cos) + (pi_v<Out> / 18.0); // Add 10 degrees in radians

  Out sector =
      std::pow((std::sqrt(d_euc_squared) + magnitude_difference), 2) * theta;
  Out triangle = norm_x * norm_y * std::sin(theta) / 4;

  return triangle * sector;
}

template <typename Out, typename It> Out yule(It xbegin, It xend, It ybegin) {
  std::size_t num_true_true = 0;
  std::size_t num_true_false = 0;
  std::size_t num_false_true = 0;
  std::size_t num_false_false = 0;

  for (It xit = xbegin, yit = ybegin; xit != xend; ++xit, ++yit) {
    bool x_true = *xit != 0;
    bool y_true = *yit != 0;
    num_true_true += x_true && y_true;
    num_true_false += x_true && !y_true;
    num_false_true += !x_true && y_true;
  }

  num_false_false = std::distance(xbegin, xend) - num_true_true -
                    num_true_false - num_false_true;

  if (num_true_false == 0 || num_false_true == 0) {
    return 0;
  }
  return (2 * num_true_false * num_false_true) /
         static_cast<Out>(num_true_true * num_false_false +
                          num_true_false * num_false_true);
}

template <typename Out, typename It>
std::vector<Out> rankdata(It begin, It end) {
  std::vector<Out> ranks(std::distance(begin, end));
  std::vector<size_t> indices(ranks.size());
  std::iota(indices.begin(), indices.end(), 0);

  std::sort(indices.begin(), indices.end(),
            [&](size_t a, size_t b) { return *(begin + a) < *(begin + b); });

  // Calculate dense ranks
  for (size_t i = 0; i < indices.size(); ++i) {
    ranks[indices[i]] = i + 1;
  }

  // Handle ties by averaging ranks
  for (size_t i = 0; i < ranks.size();) {
    size_t j = i;
    Out sum_ranks = 0;
    while (j < ranks.size() && *(begin + indices[i]) == *(begin + indices[j])) {
      sum_ranks += ranks[indices[j]];
      ++j;
    }

    Out average_rank = sum_ranks / (j - i);
    for (size_t k = i; k < j; ++k) {
      ranks[indices[k]] = average_rank;
    }

    i = j;
  }

  return ranks;
}

// Note that this is done *in-place* to avoid unnecessary copying
template <typename T> void normalize(std::vector<T> &vec, std::size_t ndim) {
  constexpr T MIN_NORM = std::numeric_limits<T>::min();

  for (auto start_it = vec.begin(); start_it != vec.end(); start_it += ndim) {
    T norm = std::sqrt(std::inner_product(start_it, start_it + ndim, start_it,
                                          T{0})) +
             MIN_NORM;
    std::transform(start_it, start_it + ndim, start_it,
                   [norm](T val) { return val / norm; });
  }
}

// Note that this is done *in-place* to avoid unnecessary copying
template <typename T> void mean_center(std::vector<T> &vec, std::size_t ndim) {
  for (auto start_it = vec.begin(); start_it != vec.end(); start_it += ndim) {
    T mu = std::accumulate(start_it, start_it + ndim, T{0}) / ndim;
    std::transform(start_it, start_it + ndim, start_it,
                   [mu](T val) { return val - mu; });
  }
}

template <typename T>
void mean_center_and_normalize(std::vector<T> &vec, std::size_t ndim) {
  mean_center(vec, ndim);
  normalize(vec, ndim);
}

} // namespace tdoann
#endif // TDOANN_DISTANCE_H
// NOLINTEND(readability-identifier-length)
