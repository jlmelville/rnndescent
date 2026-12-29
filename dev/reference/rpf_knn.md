# Find nearest neighbors using a random projection forest

Returns the approximate k-nearest neighbor graph of a dataset by
searching multiple random projection trees, a variant of k-d trees
originated by Dasgupta and Freund (2008).

## Usage

``` r
rpf_knn(
  data,
  k,
  metric = "euclidean",
  use_alt_metric = TRUE,
  n_trees = NULL,
  leaf_size = NULL,
  max_tree_depth = 200,
  include_self = TRUE,
  ret_forest = FALSE,
  margin = "auto",
  n_threads = 0,
  verbose = FALSE,
  obs = "R"
)
```

## Arguments

- data:

  Matrix of `n` items to generate neighbors for, with observations in
  the rows and features in the columns. Optionally, input can be passed
  with observations in the columns, by setting `obs = "C"`, which should
  be more efficient. Possible formats are
  [`base::data.frame()`](https://rdrr.io/r/base/data.frame.html),
  [`base::matrix()`](https://rdrr.io/r/base/matrix.html) or
  [`Matrix::sparseMatrix()`](https://rdrr.io/pkg/Matrix/man/sparseMatrix.html).
  Sparse matrices should be in `dgCMatrix` format. Dataframes will be
  converted to `numerical` matrix format internally, so if your data
  columns are `logical` and intended to be used with the specialized
  binary `metric`s, you should convert it to a logical matrix first
  (otherwise you will get the slower dense numerical version). Numeric
  feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf` are not
  allowed.

- k:

  Number of nearest neighbors to return. Optional if `init` is
  specified.

- metric:

  Type of distance calculation to use. One of:

  - `"braycurtis"`

  - `"canberra"`

  - `"chebyshev"`

  - `"correlation"` (1 minus the Pearson correlation)

  - `"cosine"`

  - `"dice"`

  - `"dot"` (1 minus the normalized dot product, capped at 1; 1 if
    either vector is zero)

  - `"euclidean"`

  - `"hamming"`

  - `"haversine"` (great-circle distance for 2D latitude/longitude in
    *radians*; an error will be raised if values that appear to be
    supplied in degrees are encountered)

  - `"hellinger"`

  - `"jaccard"`

  - `"jensenshannon"`

  - `"kulsinski"`

  - `"sqeuclidean"` (squared Euclidean)

  - `"manhattan"`

  - `"matching"` (fraction of features whose zero/nonzero indicators
    differ)

  - `"rogerstanimoto"`

  - `"russellrao"`

  - `"sokalmichener"`

  - `"sokalsneath"`

  - `"spearmanr"` (1 minus the Spearman rank correlation)

  - `"symmetrickl"` (symmetric Kullback-Leibler divergence)

  - `"trueangular"` (angle between vectors divided by pi; 0 for two zero
    vectors and 1/2 when exactly one vector is zero)

  - `"tsss"` (Triangle Area Similarity-Sector Area Similarity or TS-SS
    metric)

  - `"yule"`

  For non-sparse data, the following variants are available with
  preprocessing: this trades memory for a potential speed up during the
  distance calculation. Some minor numerical differences should be
  expected compared to the non-preprocessed versions:

  - `"cosine-preprocess"`: `cosine` with preprocessing.

  - `"correlation-preprocess"`: `correlation` with preprocessing.

  For non-sparse binary data passed as a `logical` matrix, the following
  metrics have specialized variants which should be substantially faster
  than the non-binary variants (in other cases the logical data will be
  treated as a dense numeric vector of 0s and 1s):

  - `"dice"`

  - `"hamming"`

  - `"jaccard"`

  - `"kulsinski"`

  - `"matching"`

  - `"rogerstanimoto"`

  - `"russellrao"`

  - `"sokalmichener"`

  - `"sokalsneath"`

  - `"yule"`

  Note that if `margin = "explicit"`, the metric is only used to
  determine whether an "angular" or "Euclidean" distance is used to
  measure the distance between split points in the tree.

- use_alt_metric:

  If `TRUE`, use alternative scores such as squared Euclidean distance
  internally and return distances in the requested metric. With
  `metric = "jaccard"` and a dense logical matrix, construction uses
  ordinary packed Jaccard. Queries using the resulting Jaccard forest
  use log scoring by default. Set `use_alt_metric = FALSE` to use
  ordinary Jaccard for queries.

- n_trees:

  The number of trees to use in the RP forest. A larger number will give
  more accurate results at the cost of a longer computation time. The
  default of `NULL` means that the number is chosen based on the number
  of observations in `data`.

- leaf_size:

  The maximum number of items that can appear in a leaf. The default of
  `NULL` means that the number of leaves is chosen based on the number
  of requested neighbors `k`.

- max_tree_depth:

  The maximum depth of the tree to build (default = 200). If the maximum
  tree depth is exceeded then the leaf size of a tree may exceed
  `leaf_size` which can result in a large number of neighbor distances
  being calculated. If `verbose = TRUE` a message will be logged to
  indicate that the leaf size is large. However, increasing the
  `max_tree_depth` may not help: it may be that there is something
  unusual about the distribution of your data set under your chose
  `metric` that makes a tree-based initialization inappropriate.

- include_self:

  If `TRUE` (the default), each observation is eligible to be its own
  neighbor. Ties can put it later in the list or leave it out entirely.
  If you need self in the first column, use
  [`self_first_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md)
  and supply `self_dist` if self may be missing. Set
  `include_self = FALSE` to exclude self when building the graph.

- ret_forest:

  If `TRUE`, add a `forest` element to the result for querying with
  [`rpf_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_knn_query.md)
  or filtering with
  [`rpf_filter()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_filter.md).

- margin:

  How a tree assigns observations to a side of a split. `"explicit"`
  uses a stored hyperplane and offset. `"implicit"` compares distances
  to the two observations that define the split. The default, `"auto"`,
  uses implicit margins for dense logical data with a packed binary
  metric such as `"hamming"`, and explicit margins otherwise.

- n_threads:

  Number of threads to use.

- verbose:

  If `TRUE`, log information to the console.

- obs:

  set to `"C"` to indicate that the input `data` orientation stores each
  observation as a column. The default `"R"` means that observations are
  stored in each row. Storing the data by row is usually more
  convenient, but internally your data will be converted to column
  storage. Passing it already column-oriented will save some memory and
  (a small amount of) CPU usage.

## Value

the approximate nearest neighbor graph as a list containing:

- `idx` an n by k matrix containing the nearest neighbor indices.

- `dist` an n by k matrix containing the nearest neighbor distances.

- `forest` (if `ret_forest = TRUE`) the RP forest that generated the
  neighbor graph, which can be used to query new data.

`k` neighbors per observation are not guaranteed to be found. Missing
data is represented with an index of `0` and a distance of `NA`.

## Details

Use
[`remove_self_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md)
to exclude self from an existing graph. This function and
[`self_first_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md)
identify self by row number, so a different observation at distance zero
still counts as a neighbor. Each row must have enough nonself neighbors
for the requested output width.

## References

Dasgupta, S., & Freund, Y. (2008, May). Random projection trees and low
dimensional manifolds. In *Proceedings of the fortieth annual ACM
symposium on Theory of computing* (pp. 537-546).
[doi:10.1145/1374376.1374452](https://doi.org/10.1145/1374376.1374452) .

## See also

[`rpf_filter()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_filter.md),
[`nnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/nnd_knn.md)

## Examples

``` r
# Find 4 (approximate) nearest neighbors using Euclidean distance
# If you pass a data frame, non-numeric columns are removed
iris_nn <- rpf_knn(iris, k = 4, metric = "euclidean", leaf_size = 3)

# If you want to initialize another method (e.g. nearest neighbor descent)
# with the result of the RP forest, then it's more efficient to skip
# evaluating whether an item is a neighbor of itself by setting
# `include_self = FALSE`:
iris_rp <- rpf_knn(iris, k = 4, n_trees = 3, include_self = FALSE)
# for future querying you may want to also return the RP forest:
iris_rpf <- rpf_knn(iris,
  k = 4, n_trees = 3, include_self = FALSE,
  ret_forest = TRUE
)
```
