//  rnndescent -- An R package for nearest neighbor descent
//
//  Copyright (C) 2026 James Melville
//  This file is part of rnndescent and is distributed under the terms of the
//  GNU General Public License, version 3 or later.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Rcpp.h>

namespace {

// Dense column-major coordinates. Row IDs are zero based until graph return.
// Search keys sort by rounded Euclidean distance and then original row ID.
template <std::size_t Dim> class KdTree {
  static_assert(Dim == 2 || Dim == 3);
  static constexpr int leaf_size = 24;

public:
  using Point = std::array<double, Dim>;
  using Hit = std::pair<double, int>;

private:
  struct Item {
    Point x;
    int row;
  };
  struct Box {
    Point lo, hi;
    int begin, end;
    int left = -1, right = -1;
  };
  std::vector<Item> items;
  std::vector<Box> boxes;

  static void check(const Point &p) {
    // Leave room for three squared differences between opposite extremes.
    const double limit = std::sqrt(std::numeric_limits<double>::max() / 16);
    // For binary64 this is 2^-459. Distinct admitted coordinates differ by
    // at least sqrt(DBL_MIN), so a nonzero component square stays normal.
    const double lower = std::sqrt(std::numeric_limits<double>::min()) /
                         std::numeric_limits<double>::epsilon();
    for (double x : p)
      if (!std::isfinite(x) || std::abs(x) > limit ||
          (x != 0 && std::abs(x) < lower))
        throw std::invalid_argument(
            "Coordinates outside the safe double-precision range. "
            "Please rescale all coordinates by the same factor.");
  }

  // Use identical monotone operations for point and box distance. Round
  // each product before addition to keep the comparison portable under FMA.
  static double distance(const Point &a, const Point &b) {
    double sum = 0;
    for (std::size_t d = 0; d < Dim; ++d) {
      const double diff = a[d] - b[d];
      const volatile double sq = diff * diff;
      sum += sq;
    }
    return std::sqrt(sum);
  }

  double bound(int node, const Point &q) const {
    const auto &box = boxes[node];
    Point closest{};
    for (std::size_t d = 0; d < Dim; ++d)
      closest[d] = std::clamp(q[d], box.lo[d], box.hi[d]);
    return distance(q, closest);
  }

  int build(int begin, int end) {
    const int node = static_cast<int>(boxes.size());
    Box box{items[begin].x, items[begin].x, begin, end};
    for (int i = begin + 1; i < end; ++i)
      for (std::size_t d = 0; d < Dim; ++d) {
        box.lo[d] = std::min(box.lo[d], items[i].x[d]);
        box.hi[d] = std::max(box.hi[d], items[i].x[d]);
      }
    boxes.push_back(box);
    if (end - begin > leaf_size) {
      std::size_t axis = 0;
      for (std::size_t d = 1; d < Dim; ++d)
        if (box.hi[d] - box.lo[d] > box.hi[axis] - box.lo[axis])
          axis = d;
      const int mid = begin + (end - begin) / 2;
      std::nth_element(items.begin() + begin, items.begin() + mid,
                       items.begin() + end,
                       [axis](const Item &a, const Item &b) {
                         return a.x[axis] < b.x[axis];
                       });
      const int l = build(begin, mid), r = build(mid, end);
      boxes[node].left = l;
      boxes[node].right = r;
    }
    return node;
  }

  void scan(int node, const Point &q, int skip, std::size_t k,
            std::vector<Hit> &out) const {
    const auto &box = boxes[node];
    if (box.left < 0) {
      for (int i = box.begin; i < box.end; ++i) {
        const auto &p = items[i];
        if (p.row == skip)
          continue;
        const Hit h{distance(q, p.x), p.row};
        if (out.size() == k) {
          if (!(h < out.front()))
            continue;
          std::pop_heap(out.begin(), out.end());
          out.pop_back();
        }
        out.push_back(h);
        std::push_heap(out.begin(), out.end());
      }
      return;
    }
    int a = box.left, b = box.right;
    double da = bound(a, q), db = bound(b, q);
    if (db < da) {
      std::swap(a, b);
      std::swap(da, db);
    }
    // Equality can hide a smaller row ID. Re-check after the first child.
    if (out.size() < k || da <= out.front().first)
      scan(a, q, skip, k, out);
    if (out.size() < k || db <= out.front().first)
      scan(b, q, skip, k, out);
  }

public:
  static Point read_row(const double *x, int n, int row) {
    Point p{};
    for (std::size_t d = 0; d < Dim; ++d)
      p[d] = x[d * n + row];
    return p;
  }

  KdTree(const double *x, int n) {
    items.reserve(n);
    for (int i = 0; i < n; ++i) {
      Point p = read_row(x, n, i);
      check(p);
      items.push_back({p, i});
    }
    build(0, n);
  }

  // The tree owns its reference rows. Scratch belongs to the querying caller.
  void query(const Point &q, int skip, std::size_t k,
             std::vector<Hit> &out) const {
    check(q);
    out.clear();
    scan(0, q, skip, k, out);
    std::sort_heap(out.begin(), out.end());
  }
};

template <std::size_t D>
void search_tree(const Rcpp::NumericMatrix &x, const Rcpp::NumericMatrix &q,
                 bool exclude, Rcpp::IntegerMatrix &idx,
                 Rcpp::NumericMatrix &dist) {
  using Tree = KdTree<D>;
  Tree tree(x.begin(), x.nrow());
  std::vector<typename Tree::Hit> hits;
  hits.reserve(idx.ncol());
  for (int i = 0; i < q.nrow(); ++i) {
    Rcpp::checkUserInterrupt();
    tree.query(Tree::read_row(q.begin(), q.nrow(), i), exclude ? i : -1,
               idx.ncol(), hits);
    for (int j = 0; j < idx.ncol(); ++j) {
      idx(i, j) = hits[j].second + 1;
      dist(i, j) = hits[j].first;
    }
  }
}

} // namespace

// [[Rcpp::export(rng = false)]]
Rcpp::List rnn_kdtree(const Rcpp::NumericMatrix &reference,
                      Rcpp::Nullable<Rcpp::NumericMatrix> query, int k,
                      bool exclude_self) {
  const auto q = query.isNull() ? reference : Rcpp::NumericMatrix(query.get());
  if (exclude_self && query.isNotNull())
    Rcpp::stop("Exclusion needs the same rows");
  if (q.ncol() != reference.ncol() || (q.ncol() != 2 && q.ncol() != 3) ||
      k < 1 || k > reference.nrow() - exclude_self)
    Rcpp::stop("Invalid dimensions or k for k-d tree search");
  Rcpp::IntegerMatrix idx(q.nrow(), k);
  Rcpp::NumericMatrix dist(q.nrow(), k);
  if (q.ncol() == 2)
    search_tree<2>(reference, q, exclude_self, idx, dist);
  else
    search_tree<3>(reference, q, exclude_self, idx, dist);
  return Rcpp::List::create(Rcpp::_["idx"] = idx, Rcpp::_["dist"] = dist);
}
