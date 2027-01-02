# Convert a nearest neighbor graph into a search graph

Create a graph using existing nearest neighbor data to balance search
speed and accuracy using the occlusion pruning and truncation strategies
of Harwood and Drummond (2016). The resulting search graph should be
more efficient for querying new data than the original nearest neighbor
graph.

## Usage

``` r
prepare_search_graph(
  data,
  graph,
  metric = "euclidean",
  use_alt_metric = TRUE,
  diversify_prob = 1,
  pruning_degree_multiplier = 1.5,
  prune_reverse = FALSE,
  n_threads = 0,
  verbose = FALSE,
  obs = "R"
)
```

## Arguments

- data:

  Matrix of `n` items, with observations in the rows and features in the
  columns. Optionally, input can be passed with observations in the
  columns, by setting `obs = "C"`, which should be more efficient.
  Possible formats are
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

- graph:

  Neighbor graph for `data`, either a list with `n` by `k` matrices
  `idx` and `dist` or a square `dgCMatrix` of distances. The outgoing
  neighbors of observation `i` belong in row `i` of the list matrices or
  column `i` of the sparse matrix. To convert a list, use
  [`knn_to_sparse()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_to_sparse.md)
  with `transpose = TRUE`.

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

- use_alt_metric:

  If `TRUE`, use alternative scores such as squared Euclidean distance
  internally and return distances in the requested metric. With
  `metric = "jaccard"` and a dense logical matrix, construction uses
  ordinary packed Jaccard.

- diversify_prob:

  Probability of removing an occluded neighbor. For example, when
  searching from `i`, a closer neighbor `p` can provide a route to a
  more distant neighbor `q` if `q` is closer to `p` than to `i`. The
  direct edge to `q` is then a candidate for removal. Pruning applies
  separately to forward and reverse neighbors. Set to `1` to remove all
  such candidates, or `0` or `NULL` to skip this step.

- pruning_degree_multiplier:

  Positive multiplier controlling the maximum number of outgoing edges
  per observation. The limit is
  `max(1, round(k * pruning_degree_multiplier))`, where `k` is the input
  list width or the mean number of stored entries per sparse matrix
  column. The closest neighbors in the merged graph are retained,
  regardless of edge direction before merging. Set to `NULL` or `Inf` to
  skip this limit.

- prune_reverse:

  If `TRUE`, also apply the degree limit before pruning occluded reverse
  neighbors. This can reduce the cost for points listed by many other
  observations.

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

A sparse `dgCMatrix` with the outgoing neighbors of observation `i` in
column `i`. Pass this matrix directly to
[`graph_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/graph_knn_query.md).
To count incoming edges with
[`k_occur()`](https://jlmelville.github.io/rnndescent/dev/reference/k_occur.md),
transpose it first.

## Details

A graph search follows outgoing edges from its starting points. If no
other observation lists a point, a search can only find it by starting
there. Adding the reverse of each edge lets the search follow a
connection in either direction. This can give a popular point many more
neighbors to visit, often with considerable overlap among their
neighborhoods.

Reversing edges cannot connect separate components of the undirected
graph. To inspect those components, use
[`knn_components()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_components.md)
on the original neighbor lists. To keep only pairs that already list
each other, use
[`mutual_mask()`](https://jlmelville.github.io/rnndescent/dev/reference/mutual_mask.md).

To balance accuracy and search time, `prepare_search_graph()` can prune
redundant edges and limit the number of outgoing edges per point. The
resulting search graph can be asymmetric or disconnected.

1.  Optionally remove occluded forward neighbors.

2.  Reverse the remaining edges.

3.  Optionally limit the reverse degree and prune occluded reverse
    neighbors.

4.  Merge the forward and reverse graphs.

5.  Apply the final degree limit, if enabled.

Explicit zero distances in the `graph` will be converted to a small
positive number to avoid being dropped in the sparse representation. The
one exception is the "self" distance, i.e. any edge in the `graph` which
links a node to itself (the diagonal of the sparse distance matrix).
These trivial edges aren't useful for search purposes and are always
dropped.

## References

Harwood, B., & Drummond, T. (2016). Fanng: Fast approximate nearest
neighbour graphs. In *Proceedings of the IEEE Conference on Computer
Vision and Pattern Recognition* (pp. 5713-5722).

Jayaram Subramanya, S., Devvrit, F., Simhadri, H. V., Krishnawamy, R., &
Kadekodi, R. (2019). Diskann: Fast accurate billion-point nearest
neighbor search on a single node. *Advances in Neural Information
Processing Systems*, *32*.

## See also

[`graph_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/graph_knn_query.md)

## Examples

``` r
# 100 reference iris items
iris_ref <- iris[iris$Species %in% c("setosa", "versicolor"), ]

# 50 query items
iris_query <- iris[iris$Species == "virginica", ]

# First, find the approximate 4-nearest neighbor graph for the references:
ref_ann_graph <- nnd_knn(iris_ref, k = 4)

# Reverse edges cannot bridge gaps between these components.
knn_components(ref_ann_graph)$n_components
#> [1] 2
ref_search_graph <- prepare_search_graph(iris_ref, ref_ann_graph)

# Using the search graph rather than the ref_ann_graph directly may give
# more accurate or faster results
iris_query_nn <- graph_knn_query(
  query = iris_query, reference = iris_ref,
  reference_graph = ref_search_graph, k = 4, metric = "euclidean",
  verbose = TRUE
)
#> 04:53:19 Using alt metric 'sqeuclidean' for 'euclidean'
#> 04:53:19 Initializing from random neighbors
#> 04:53:19 Generating random k-nearest neighbor graph from reference with k = 4
#> 04:53:19 Searching nearest neighbor graph with epsilon = 0.1 and max_search_fraction = 1
#> 04:53:19 Finished
```
