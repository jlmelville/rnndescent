# Find exact Euclidean neighbors in two or three dimensions

Use `kdtree_knn()` to find neighbors within a dataset and
`kdtree_knn_query()` to find neighbors of new points in a reference
dataset. Each call builds a k-d tree and searches it on one thread.

## Usage

``` r
kdtree_knn(data, k, exclude_self = FALSE, obs = "R")

kdtree_knn_query(query, reference, k, obs = "R")
```

## Arguments

- data, reference:

  A dense numeric matrix with two or three features, or a data frame.
  Only numeric columns of a data frame are used.

- k:

  Number of neighbors to return per point, up to the number of eligible
  reference points.

- exclude_self:

  If `TRUE`, exclude each observation from its own neighbors by index.
  Other observations at the same coordinates remain eligible. By
  default, each observation competes with all the others, so a tie can
  place it after another point or outside the first `k`.

- obs:

  Whether observations are rows (`"R"`, the default) or columns (`"C"`).

- query:

  Points to look up, in the same orientation and feature order as
  `reference`. All reference points are eligible, even when a query
  matches a reference point exactly.

## Value

A list with two matrices. Each has one row per observation in `data` or
`query` and `k` columns. `idx` contains 1-based integer indices into
`data` or `reference`. `dist` contains Euclidean distances in the
original units, sorted from smallest to largest.

## Details

The search uses double precision for coordinates and distances. It
orders neighbors by the distance after taking the square root, breaking
ties by the smaller original index.
[`brute_force_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/brute_force_knn.md)
and
[`brute_force_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/brute_force_knn_query.md)
use single precision internally, so very close neighbors can differ. For
a few queries, a brute force scan can be faster than building a tree.

Coordinates must be finite. Zero is allowed. To keep squared differences
in range, nonzero absolute values must lie between
`sqrt(.Machine$double.xmin) / .Machine$double.eps` and
`sqrt(.Machine$double.xmax / 16)`, inclusive. If needed, multiply all
coordinates, including queries, by the same positive factor and divide
the returned distances by that factor. For data spanning very different
scales, there may be no suitable factor.

## Examples

``` r
points <- rbind(c(0, 0), c(0, 0), c(3, 4))
kdtree_knn(points, k = 1, exclude_self = TRUE)
#> $idx
#>      [,1]
#> [1,]    2
#> [2,]    1
#> [3,]    1
#> 
#> $dist
#>      [,1]
#> [1,]    0
#> [2,]    0
#> [3,]    5
#> 
kdtree_knn_query(matrix(c(0, 0), nrow = 1), points, k = 2)
#> $idx
#>      [,1] [,2]
#> [1,]    1    2
#> 
#> $dist
#>      [,1] [,2]
#> [1,]    0    0
#> 
```
