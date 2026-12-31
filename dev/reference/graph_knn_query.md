# Query a search graph for nearest neighbors

Run queries against a search graph, to return nearest neighbors taken
from the reference data used to build that graph.

## Usage

``` r
graph_knn_query(
  query,
  reference,
  reference_graph,
  k = NULL,
  metric = "euclidean",
  init = NULL,
  epsilon = 0.1,
  max_search_fraction = 1,
  use_alt_metric = TRUE,
  n_threads = 0,
  verbose = FALSE,
  obs = "R",
  return_distances = TRUE
)
```

## Arguments

- query:

  Matrix of `n` query items, with observations in the rows and features
  in the columns. Optionally, the data may be passed with the
  observations in the columns, by setting `obs = "C"`, which should be
  more efficient. The `reference` data must be passed in the same
  orientation as `query`. Possible formats are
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

- reference:

  Matrix of `m` reference items, with observations in the rows and
  features in the columns. The nearest neighbors to the queries are
  calculated from this data. Optionally, the data may be passed with the
  observations in the columns, by setting `obs = "C"`, which should be
  more efficient. The `query` data must be passed in the same format and
  orientation as `reference`. Possible formats are
  [`base::data.frame()`](https://rdrr.io/r/base/data.frame.html),
  [`base::matrix()`](https://rdrr.io/r/base/matrix.html) or
  [`Matrix::sparseMatrix()`](https://rdrr.io/pkg/Matrix/man/sparseMatrix.html).
  Sparse matrices should be in `dgCMatrix` format. Numeric feature
  values must be finite: `NA`, `NaN`, `Inf` and `-Inf` are not allowed.

- reference_graph:

  Search graph of the `reference` data. Pass the result of
  [`prepare_search_graph()`](https://jlmelville.github.io/rnndescent/dev/reference/prepare_search_graph.md)
  directly. You can also use a neighbor list from
  [`nnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/nnd_knn.md)
  or a square `dgCMatrix` with the outgoing neighbors of observation `i`
  in column `i`. To convert a list to this format, use
  `knn_to_sparse(graph, transpose = TRUE)`.

- k:

  Number of nearest neighbors to return. With an initial matrix or
  graph, the default is its width. With `init = NULL` and a graph list
  in `reference_graph`, the default is the width of that graph.
  Otherwise supply `k` explicitly.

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

- init:

  Starting neighbors for each query. Use `NULL` for random neighbors or
  supply a random projection forest from
  [`rpf_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_build.md)
  or
  [`rpf_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_knn.md)
  with `ret_forest = TRUE`. A forest supplies both `metric` and
  `use_alt_metric` for the whole search. The corresponding arguments to
  `graph_knn_query()` are ignored. To choose the starting points, supply
  a matrix of reference indices or a list with an `idx` matrix and an
  optional `dist` matrix of the same size. Supply one row per query,
  nearest first. Keep each distance with its index and use the requested
  `metric`. Omit `dist` to calculate it. All indices are checked. The
  search takes the first `k` columns without sorting, even when you
  supply distances. At a tie, put the neighbors you prefer first. Random
  neighbors fill empty slots before the search budget applies.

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

- use_alt_metric:

  If `TRUE`, use faster metrics that maintain the ordering of distances
  internally (e.g. squared Euclidean distances if using
  `metric = "euclidean"`), then apply a correction at the end. Probably
  the only reason to set this to `FALSE` is if you suspect that some
  sort of numeric issue is occurring with your data in the alternative
  code path. If a search forest is used for initialization via the
  `init` parameter, then the metric is fetched from there and this
  setting is ignored.

- n_threads:

  Number of threads to use.

- verbose:

  If `TRUE`, log information to the console.

- obs:

  Set to `"R"` (the default) for observations in rows or `"C"` for
  observations in columns. Use the same orientation for `query` and
  `reference`. A supplied neighbor matrix still has one row per query.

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

A greedy beam search is used to query the graph, combining two search
pruning strategies. The first, due to Iwasaki and Miyazaki (2018), only
considers new candidates within a relative distance of the current
furthest neighbor in the query's graph. The second, due to Harwood and
Drummond (2016), puts a limit on the absolute number of distance
calculations to carry out. See the `epsilon` and `max_search_fraction`
parameters respectively.

## References

Harwood, B., & Drummond, T. (2016). Fanng: Fast approximate nearest
neighbour graphs. In *Proceedings of the IEEE Conference on Computer
Vision and Pattern Recognition* (pp. 5713-5722).

Iwasaki, M., & Miyazaki, D. (2018). Optimization of indexing based on
k-nearest neighbor graph for proximity search in high-dimensional data.
*arXiv preprint arXiv:1810.07355*.

## Examples

``` r
# 100 reference iris items
iris_ref <- iris[iris$Species %in% c("setosa", "versicolor"), ]

# 50 query items
iris_query <- iris[iris$Species == "versicolor", ]

# First, find the approximate 4-nearest neighbor graph for the references:
iris_ref_graph <- nnd_knn(iris_ref, k = 4)

# For each item in iris_query find the 4 nearest neighbors in iris_ref.
# You need to pass both the reference data and the reference graph.
# If you pass a data frame, non-numeric columns are removed.
# set verbose = TRUE to get details on the progress being made
iris_query_nn <- graph_knn_query(iris_query, iris_ref, iris_ref_graph,
  k = 4, metric = "euclidean", verbose = TRUE
)
#> 18:08:00 Using alt metric 'sqeuclidean' for 'euclidean'
#> 18:08:00 Initializing from random neighbors
#> 18:08:00 Generating random k-nearest neighbor graph from reference with k = 4
#> 18:08:00 Searching nearest neighbor graph with epsilon = 0.1 and max_search_fraction = 1
#> 18:08:00 Finished

# A more complete example, converting the initial knn into a search graph
# and using a filtered random projection forest to initialize the search
# create initial knn and forest
iris_ref_graph <- nnd_knn(iris_ref, k = 4, init = "tree", ret_forest = TRUE)
# keep the best tree in the forest
forest <- rpf_filter(iris_ref_graph, n_trees = 1)
# expand the knn into a search graph
iris_ref_search_graph <- prepare_search_graph(iris_ref, iris_ref_graph)
# run the query with the improved graph and initialization
iris_query_nn <- graph_knn_query(iris_query, iris_ref, iris_ref_search_graph,
  init = forest, k = 4
)
```
