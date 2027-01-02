# Query an index for approximate nearest neighbors

Takes a nearest neighbor index produced by
[`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md)
and uses it to find the nearest neighbors of a query set of
observations, using a back-tracking search with the search size
determined by the method of Iwasaki and Miyazaki (2018). For further
control over the search effort, the number of distance calculations
during graph traversal can also be bounded, similar to the method of
Harwood and Drummond (2016).

## Usage

``` r
rnnd_query(
  index,
  query,
  k = 30,
  epsilon = 0.1,
  max_search_fraction = 1,
  init = NULL,
  n_threads = 0,
  verbose = FALSE,
  obs = "R",
  return_distances = TRUE
)
```

## Arguments

- index:

  A nearest neighbor index produced by
  [`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md)
  or a prepared index from
  [`rnnd_prepare()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_prepare.md).
  Prepared sparse indexes require sparse query data. Prepared dense
  logical indexes require dense logical query data.

- query:

  Matrix of `n` query items, with observations in the rows and features
  in the columns. Optionally, the data may be passed with the
  observations in the columns, by setting `obs = "C"`, which should be
  more efficient. Possible formats are
  [`base::data.frame()`](https://rdrr.io/r/base/data.frame.html),
  [`base::matrix()`](https://rdrr.io/r/base/matrix.html) or
  [`Matrix::sparseMatrix()`](https://rdrr.io/pkg/Matrix/man/sparseMatrix.html).
  Sparse matrices should be in `dgCMatrix` format. Dataframes will be
  converted to `numerical` matrix format internally, so if your data
  columns are `logical` and intended to be used with the specialized
  binary `metric`s, you should convert it to a logical matrix first
  (otherwise you will get the slower dense numerical version). The
  reference and query data must both be sparse or both be dense. Numeric
  feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf` are not
  allowed.

- k:

  Number of nearest neighbors to return. With a supplied matrix or graph
  in `init`, set `k = NULL` to use its width.

- epsilon:

  Controls how far to explore beyond the current neighbors during graph
  search (Iwasaki and Miyazaki, 2018). The search multiplies the
  distance to the farthest current neighbor by `1 + epsilon` on the
  internal distance scale. Default Euclidean search uses squared
  distances, so `epsilon = 0.1` (the default) allows an ordinary
  Euclidean distance about 4.88% larger (`sqrt(1.1) - 1`). With
  `use_alt_metric = FALSE` for the search or when building the index,
  the same value allows 10% more Euclidean distance. Larger values can
  improve accuracy at the cost of more distance calculations. Set
  `epsilon = 0` for greedy search. The search can explore the farthest
  current neighbor if its distance is positive, but a new candidate must
  be strictly closer to replace it. Use `verbose = TRUE` to see the
  counts and `max_search_fraction` to limit the work.

- max_search_fraction:

  Maximum fraction of reference observations to score per query during
  graph traversal. The default is 1. At 0, the search returns the
  starting neighbors. Finding those starting neighbors and filling any
  empty slots takes place before this budget applies.

- init:

  Starting neighbors for each query. By default an ordinary index uses
  its stored search forest, or random neighbors if it has no forest. To
  choose the starting points, supply a matrix of reference indices, a
  graph list with `idx` and optional `dist`, or a compatible random
  projection forest. Build the forest with the same reference data in
  the same order and the same `metric` as the index. The forest's
  `use_alt_metric` setting applies to the search. For a matrix or graph,
  supply one row per query, nearest first. Only the first `k` columns
  are used, even when `dist` is supplied. See
  [`graph_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/graph_knn_query.md)
  for details. A prepared index requires `init = NULL`. Choose its
  forest when calling
  [`rnnd_prepare()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_prepare.md).

- n_threads:

  Number of threads to use.

- verbose:

  If `TRUE`, log information to the console.

- obs:

  Set to `"R"` (the default) for one query per row or `"C"` for one
  query per column. A supplied neighbor matrix still has one row per
  query.

- return_distances:

  If `FALSE`, return only the neighbor indices. The search still uses
  distances to rank neighbors but skips creating the final distance
  matrix.

## Value

By default, a list of two matrices with one row per query and `k`
columns. `idx` contains the 1-based indices of the nearest reference
observations and `dist` contains their distances in the requested
metric. With `return_distances = FALSE`, the result is the integer
matrix `idx` alone.

## Details

For a handle prepared with `compact = TRUE` in
[`rnnd_prepare()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_prepare.md),
`max_search_fraction` limits graph traversal. The final cosine distance
calculations are separate from this budget. A zero budget returns the
same starting neighbors as ordinary preparation with the same seeds.

To estimate recall, run
[`brute_force_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/brute_force_knn_query.md)
on a sample of your queries using the full reference data, the same
metric and the same `k`. Compare the two results for those queries with
[`neighbor_overlap()`](https://jlmelville.github.io/rnndescent/dev/reference/neighbor_overlap.md).
Both searches convert numeric inputs to single precision. For dense
correlation and Hellinger searches, brute force normalizes those inputs
in double precision. If several neighbors tie for the last place, the
two searches can return different neighbors at the same distance.

## References

Harwood, B., & Drummond, T. (2016). Fanng: Fast approximate nearest
neighbour graphs. In *Proceedings of the IEEE Conference on Computer
Vision and Pattern Recognition* (pp. 5713-5722).

Iwasaki, M., & Miyazaki, D. (2018). Optimization of indexing based on
k-nearest neighbor graph for proximity search in high-dimensional data.
*arXiv preprint* *arXiv:1810.07355*. <https://arxiv.org/abs/1810.07355>

## See also

[`rnnd_prepare()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_prepare.md)
and the [Fashion MNIST
example](https://jlmelville.github.io/rnndescent/articles/fmnist-example.html#neighbor-search).

## Examples

``` r
iris_even <- iris[seq_len(nrow(iris)) %% 2 == 0, ]
iris_odd <- iris[seq_len(nrow(iris)) %% 2 == 1, ]

iris_even_index <- rnnd_build(iris_even, k = 4)
iris_odd_nbrs <- rnnd_query(index = iris_even_index, query = iris_odd, k = 4)
exact <- brute_force_knn_query(iris_odd, iris_even, k = 4)
neighbor_overlap(iris_odd_nbrs, exact)
#> [1] 0.9166667

# Get just the reference indices for each query.
ids <- rnnd_query(iris_even_index, iris_odd, k = 4, return_distances = FALSE)
```
