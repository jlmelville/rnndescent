# Changelog

## rnndescent (development version)

### Upgrading

- **Most saved indexes from 0.3.0 or earlier can be used as they are.**
  For example, if you use Euclidean distance, you can keep your existing
  index and graph.
- **Check whether you need to rebuild.** Distance fixes can affect
  Spearman with constant rows, correlation with constant or nearly
  constant rows, Hellinger with very similar distributions, and cosine
  with very small or large vectors. If these apply, rebuild from the
  original data. Rerun
  [`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md)
  for an index or the function you used to create your graph.
  [`rnnd_prepare()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_prepare.md)
  alone keeps the old graph.
- **If you reuse starting neighbors in
  [`rnnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_knn.md)**,
  pass `init = old_graph$idx` to recalculate their distances.
- **If a model uses neighbor distances**, recheck its predictions or
  embeddings after upgrading. Distances can change even when the
  neighbor indices stay the same.
- **If you supply a forest to
  [`rnnd_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_query.md)**,
  use the same metric as the index. Previously, a different metric
  silently changed the search. This now gives an error. Omit `init` to
  use the index’s own forest.
- **If a later step depends on the random seed**, call
  [`set.seed()`](https://rdrr.io/r/base/Random.html) again before that
  step. Building trees can change subsequent random draws.

### Other changes

- For repeated queries on a dense numeric cosine index, try
  `rnnd_prepare(index, compact = TRUE)`. This can speed up searches at
  higher recall, at the cost of extra preparation time and memory.
  Neighbor IDs can change. Returned distances use the original vectors.

- Building a neighbor graph with random projection trees now limits the
  number of neighbor pairs held in memory at once, even when a single
  leaf contains many observations.

- `rnnd_prepare(index, search_forest = forest)` lets you try a different
  forest from
  [`rpf_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_build.md)
  without rebuilding the graph. You can also prepare an index built
  without trees.

- Random projection trees now give every pair of distinct observations
  in a node the same chance of defining the split. Rebuilding a forest
  or a tree-initialized graph can give different results with the same
  seed. Saved forests retain their original splits.

- [`rnnd_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_query.md)
  and
  [`graph_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/graph_knn_query.md)
  now accept `return_distances = FALSE` to return the neighbor index
  matrix alone. This skips allocating the final distance matrix and
  works with both ordinary and prepared indexes.

- With `epsilon = 0`,
  [`graph_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/graph_knn_query.md)
  and
  [`rnnd_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_query.md)
  now explore neighbors at the current distance limit when it is
  positive. Previously, with `k = 1` the search always returned its
  starting point.

- [`knn_components()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_components.md)
  identifies connected groups in a neighbor graph.
  [`mutual_mask()`](https://jlmelville.github.io/rnndescent/dev/reference/mutual_mask.md)
  selects reciprocal neighbors and can retain a minimum number of
  neighbors per row. Use
  [`component_links()`](https://jlmelville.github.io/rnndescent/dev/reference/component_links.md)
  with neighbor lists or the original data and
  [`component_forest()`](https://jlmelville.github.io/rnndescent/dev/reference/component_forest.md)
  to find connecting edges without changing the graph.

- [`kdtree_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/kdtree_knn.md)
  and
  [`kdtree_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/kdtree_knn.md)
  find exact Euclidean neighbors in two or three dimensions using double
  precision. Set `exclude_self = TRUE` in
  [`kdtree_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/kdtree_knn.md)
  to skip each point while keeping other points at the same coordinates.
  Closely spaced neighbors can differ from the existing single-precision
  brute force results.

- [`rnnd_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_query.md)
  can run faster on dense numeric data with cosine, alternative cosine
  or correlation distances when built with GCC.

- [`rnnd_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_query.md)
  can run faster on prepared dense numeric indexes when the search trees
  supply fewer than `k` neighbors. Filling the remaining slots does less
  work while preserving seeded results.

- [`k_occur()`](https://jlmelville.github.io/rnndescent/dev/reference/k_occur.md)
  now accepts `n_reference` to include zero counts for reference
  observations beyond the largest neighbor index.

- `k_occur(..., include_self = FALSE)` now excludes zero-distance self
  edges in sparse graphs. Zero-distance edges between different
  observations still count. For a graph from
  [`prepare_search_graph()`](https://jlmelville.github.io/rnndescent/dev/reference/prepare_search_graph.md),
  use `k_occur(Matrix::t(graph))` to count incoming edges.

- [`brute_force_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/brute_force_knn.md),
  [`random_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/random_knn.md)
  and their query counterparts now return `idx` as an integer matrix.
  Neighbor indices are still 1-based, with zero for missing neighbors.

- Unknown metric errors now list the metrics available for dense or
  sparse data.

- [`k_occur()`](https://jlmelville.github.io/rnndescent/dev/reference/k_occur.md)
  now reports an error for `NA` neighbor indices, which could crash R.
  Use zero for missing neighbors. Fractional indices and fractional
  values of `k` are also rejected.

- Correlation searches now distinguish small variations around a large
  mean and give distance zero between constant rows of different values.
  Previously, an anticorrelated row could rank ahead of an uncorrelated
  row.

- Hellinger searches now distinguish close distributions from exact
  matches more accurately, including on wide data and with very small or
  large weights. Small positive distances could previously be reported
  as zero.

- Sparse searches with `metric = "spearmanr"` now retain neighbors for
  constant rows, including all-zero rows. The distance is zero when both
  rows are constant and one when only one is constant.

- Dense Spearman searches now give a distance of exactly one between a
  constant row and a varying row, even with thousands of features. This
  can change which tied neighbors are returned.

- [`nnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/nnd_knn.md),
  [`rnnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_knn.md)
  and
  [`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md)
  now infer `k` from an initial index matrix when `k = NULL`. Supplied
  graphs now get the same checks on `k` as random and tree
  initialization.

- [`neighbor_overlap()`](https://jlmelville.github.io/rnndescent/dev/reference/neighbor_overlap.md)
  checks that `k` fits both graphs and returns `NaN` for graphs with no
  rows.
  [`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md)
  and
  [`prepare_search_graph()`](https://jlmelville.github.io/rnndescent/dev/reference/prepare_search_graph.md)
  reject invalid pruning controls before drawing random numbers.

- Serial graph searches, random filling of missing neighbors and graph
  pruning now check for user interrupts during long calls, including
  when `verbose = FALSE`.

- [`rnnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_knn.md)
  and
  [`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md)
  can build Euclidean graphs faster on dense matrices with observations
  in rows. With the default tree initialization, refinement can skip
  pairs already compared in the same random projection tree leaf. With
  multiple threads, refinement can run faster by filtering out these
  pairs before computing distances in batches.

- Cosine distances now preserve the direction of very small and very
  large vectors when their coordinates fit in single precision but their
  squared lengths underflow or overflow. This fixes incorrect neighbors
  and missing distances for both dense and sparse data.

- Parallel
  [`rnnd_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_query.md)
  and
  [`rpf_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_knn_query.md)
  calls can search batches of queries faster by grouping tree searches
  across workers.

- Parallel graph builds with dense data and the correlation or Hellinger
  metric can run faster, particularly with random initialization. The
  order of candidate updates can change, so rebuilding with the same
  seed may return different approximate neighbors.

- Newly built explicit random projection trees for `metric = "dot"` now
  use angular splits with either setting of `use_alt_metric`. This can
  change approximate neighbors even with the same seed. Saved trees
  retain their original splits.

- Graph queries and index preparation now reject malformed sparse graphs
  and invalid search trees before traversal.
  [`merge_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/merge_knn.md)
  rejects a first graph with no neighbor columns.

- [`nnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/nnd_knn.md),
  [`rnnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_knn.md)
  and
  [`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md)
  now reject `max_candidates` larger than the number of observations
  when running descent. Reduce the width when working with a smaller
  subset. Initialization alone (`n_iters = 0`) keeps accepting larger
  widths.

- Cosine and correlation distances now equal zero for rows that are
  finite and identical in single precision. This also applies to
  approximate searches. Previously, rounding could give a positive
  distance from a row to itself. Both metrics now keep finite distances
  between 0 and 2 for dense and sparse inputs.

- [`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md)
  now rejects out-of-range `diversify_prob` and
  `pruning_degree_multiplier` values before building the training graph
  or drawing random numbers.

- [`rnnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_knn.md)
  can now import a row-oriented dense double matrix once for both the
  explicit forest and nearest-neighbor descent. This reduces peak memory
  on wide matrices across distance metrics.

- Default Euclidean
  [`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md)
  calls on a dense double matrix with observations in rows now create
  the query reference after graph descent, reducing peak build memory.

- Parallel low-memory descent on dense numeric data now sends proposed
  neighbors directly to the workers that update each row, reducing peak
  memory during graph construction.

- Accepted spellings of tree initialization and explicit margins now use
  the same graph and index construction paths, including the single
  Euclidean hub tree for abbreviated arguments. Parallel hub-tree
  construction can share subtrees across workers regardless of feature
  count.

## rnndescent 0.3.0

CRAN release: 2026-11-26

### New features

- Use
  [`rnnd_prepare()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_prepare.md)
  to speed up repeated queries on a compatible index. To reuse the index
  in another R session, save the original index and prepare it after
  loading.
- New utilities sort and truncate neighbor graphs
  ([`sort_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md),
  [`truncate_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md)),
  move or remove self-neighbors
  ([`self_first_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md),
  [`remove_self_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md)),
  convert graphs to sparse matrices
  ([`knn_to_sparse()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_to_sparse.md)),
  and calculate distances for supplied neighbor indices
  ([`knn_distances()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_distances.md)).

### Changes that can affect results

- Distance fixes cover cosine, correlation, `trueangular`, TS-SS,
  Hellinger, Jensen–Shannon, symmetric KL, sparse Canberra on signed
  data, and explicitly stored zeros in sparse input. Rebuild affected
  graphs and indexes.
- Changes to parallel candidate selection, tree initialization, and
  filling missing neighbors can change which neighbors are returned for
  the same seed. Batched dense Euclidean and cosine calculations can
  also reorder near ties.
- Queries on dense logical Jaccard indexes now sample up to `k` distinct
  reference rows when a search tree supplies too few neighbors.

### Performance

- Faster graph and index builds, particularly for dense Euclidean,
  cosine, and binary data. Forests built solely for initialization use
  less memory.
- Faster queries for several dense metrics, including Spearman, and for
  prepared sparse cosine indexes.

### Bug fixes and input validation

- [`prepare_search_graph()`](https://jlmelville.github.io/rnndescent/dev/reference/prepare_search_graph.md)
  handles edgeless sparse graphs.
- [`prepare_search_graph()`](https://jlmelville.github.io/rnndescent/dev/reference/prepare_search_graph.md)
  respects degree limits when distances tie.
- [`random_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/random_knn.md)
  preserves sampled neighbors when sorting.
- [`neighbor_overlap()`](https://jlmelville.github.io/rnndescent/dev/reference/neighbor_overlap.md)
  skips zeros that mark missing neighbors.
- Stricter input validation includes rejecting negative features for
  Hellinger, Jensen–Shannon, and symmetric KL.
- Queries with zero observations return empty neighbor matrices.
- Improved detection of user interrupts during long operations.

## rnndescent 0.2.0

CRAN release: 2026-05-26

### New features

- Add `haversine` metric for 2D latitude/longitude data in radians. This
  is one of the metrics that was in PyNNDescent but I neglected to add
  to rnndescent for its initial release. Thank you to [Josiah
  Parry](https://github.com/JosiahParry) whose request nudged me to fill
  this gap (<https://github.com/jlmelville/rnndescent/issues/17>).

### Bug fixes and minor improvements

- Much improved input validation.
- Non-`dgCMatrix` `sparseMatrix` inputs, such as `dgRMatrix` and
  `dgTMatrix` are now normalized to `dgCMatrix` on input. Other matrices
  fail with a clearer error.
- Fix for
  [`prepare_search_graph()`](https://jlmelville.github.io/rnndescent/dev/reference/prepare_search_graph.md)
  sometimes over-pruning beyond `max_degree`.
- Fix explicit-margin RP-tree builds for `metric = "dice"` and
  `"hamming"` to use angular split geometry.
- Fix for `rpf_build(obs = "C")` where default `n_trees` used the number
  of features not the number of observations.
- Fix
  [`nnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/nnd_knn.md)
  and
  [`graph_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/graph_knn_query.md)
  sometimes failing to completely randomly fill the initial search graph
  when needed.
- Fix for `prepare_search_graph(prune_reverse = TRUE)` not pruning
  reverse edges when `diversify_prob = 0`.
- Fix for edge case when `max_search_fraction` would only result in one
  calculation, but this distance was never used.
- Fixes for
  [`k_occur()`](https://jlmelville.github.io/rnndescent/dev/reference/k_occur.md)
  when using graphs with missing data and sparse graphs with anti-hubs.
- Verbose query summaries now report the correct minimum and average
  number of distance calculations.
- Minor parallel execution robustness improvements: errors propagate
  back to R and some worker launches are avoided with small workloads.
- Minor C++ portability improvements for CRAN builds and
  high-dimensional logical metrics.
- Some C++ changes to avoid a (probably false positive) gcc16 compiler
  warning found by CRAN checks.

## rnndescent 0.1.8

CRAN release: 2025-09-05

This is a patch release to fix some M1 Mac test failures as part of CRAN
checks. No changes to non-test code (0.1.7 was a failed submission).

## rnndescent 0.1.6

CRAN release: 2024-05-14

- This is a patch release to fix an issue that occurred with the recent
  release of a new version of ‘dqrng’ on CRAN. Unfortunately, version
  0.1.5 didn’t quite work out. A fix for incorrect behavior for some
  metrics is also included (see below).

### Bug fixes and minor improvements

- Building an index with the `"cosine"`, `"jaccard"` or `"hellinger"`
  metrics could give incorrect results if maximally-dissimilar items
  were in the nearest neighbors. Thank you to [Maciej
  Beręsewicz](https://github.com/BERENZ) for the report
  (<https://github.com/jlmelville/rnndescent/issues/14>).

## rnndescent 0.1.5

CRAN release: 2024-04-18

- This is a minor release to change an internal API to support an
  upcoming release for dqrng. See
  <https://github.com/daqana/dqrng/issues/80>. Thank you to [Ralf
  Stubner](https://github.com/rstub) for the report and a patch.

## rnndescent 0.1.4

CRAN release: 2024-03-18

### New features

- New parameter: for `nnd_knn` and `rnnd_build`: `weight_by_degree`. If
  set to `TRUE`, then the candidate list in nearest neighbor descent is
  weighted in favor of low-degree items, which should make for a more
  diverse local join. There is a minor increase in computation but also
  a minor increase in accuracy.

### Bug fixes and minor improvements

- `rnnd_build` generated an error when preparing the search graph for
  some metrics (notably `cosine` and `jaccard`).
- Fix a factor of 2 error in the TS-SS metric. This does not affect the
  returned neighbors, just the distances. Thank you to reporter [Henry
  Linder](https://github.com/mhlinder)
  (<https://github.com/jlmelville/rnndescent/issues/8>).
- New parameter for `prepare_search_graph`: `use_alt_metric`. This
  behaves like the existing `use_alt_metric` parameters in other
  functions and may speed up the index preparation step in
  e.g. `rnnd_build`.
- New parameter for `rnnd_build` and `prepare_search_graph`:
  `prune_reverse`. If set to `TRUE` the reverse graph will be pruned
  using the `pruning_degree_multiplier` parameter before any
  diversification. This can help prevent an excessive amount of time
  being spent in the diversification step in the case where an item has
  a large number of neighbors (in the reverse graph this can be as large
  as the number of items in the dataset). Pruning of the merged graph
  still occurs, so this is an additional pruning step. This should have
  little effect on search results, but for backwards compatibility, the
  default is `FALSE`.

## rnndescent 0.1.3

CRAN release: 2023-12-07

CRAN resubmission to fix lingering UBSAN errors.

## rnndescent 0.1.2

### Bug fixes and minor improvements

- Some internal Address/Undefined Behavior Sanitizer fixes discovered by
  CRAN checks on the 0.1.1 submission have been fixed.

## rnndescent 0.1.1

CRAN release: 2023-11-27

Initial CRAN submission.

## rnndescent 0.0.16

### Breaking changes

- `rnnd_build` now always prepares the search graph.
- The `rnnd_prepare` function has been removed. The option to not
  prepare the search graph during index building only made sense if you
  were only interested in the k-nearest neighbor graph. Now that
  `rnnd_knn` exists for that purpose (see below), the logic of index
  building has been substantially simplified.
- The `nn_to_sparse` function has been removed.
- The `merge_knn` function has been removed, and `merge_knnl` has been
  renamed to `merge_knn`. If you were running
  e.g. `merge_knn(nn1, nn2)`, you must now use
  `merge_knn(list(nn1, nn2))`. Also the parameter `nn_graphs` has been
  renamed `graphs`.

### New features

- New function: `rnnd_knn`. Behaves a lot like `rnnd_build`, but *only*
  returns the knn graph with no index built. The index can be very large
  in size for high dimensional or large datasets, so this function is
  useful if you only care about the knn graph and won’t ever want to
  query new data.
- New function: `neighbor_overlap`. Measures the overlap of two knn
  graphs via their shared indices. A similar function was used
  extensively in some vignettes so it may have sufficient utility to be
  useful to others.
- New parameter for `rnnd_query` and `graph_knn_query`:
  `max_search_fraction`. This parameter controls the maximum number of
  nodes that can be searched during querying. If the number of nodes
  searched exceeds this fraction of the total number of nodes in the
  graph, the search will be terminated. This can be used in combination
  with `epsilon` to avoid excessive search times.

### Bug fixes and minor improvements

- The sparse `spearmanr` distance has been fixed.
- During tree-building with `n_threads = 0`, progress/interrupt
  monitoring was not occurring.
- You can provide a user-defined graph to the `init` parameter of
  `rnnd_query`.
- `rnnd_query`: if `verbose = TRUE`, a summary of the min, max and
  average number of distance queries will be logged. This can help tune
  `epsilon` and `max_search_fraction`.

## rnndescent 0.0.15

### Breaking Changes

- Standalone distance functions have been removed. They hadn’t expanded
  to match all the distances available in the nearest neighbor
  functions, nor was sparse support added. Doing so would increase the
  size of this package’s API even further. They may show up in another
  package.
- The `local_scale_nn` has been removed, for similar reasons to the
  removal of the standalone distance functions. It remains in the
  `localscale` branch of the github repo.
- The search graph returned from `prepare_search_graph` is now
  transposed. This prevents having to repeatedly transpose inside every
  call to `graph_knn_query` if multiple queries are being made. You will
  need to either regenerate any saved search graphs or transpose them
  with `Matrix::t(search_graph)`.

### New features

- New functions: `rnnd_build`, `rnnd_query` and `rnnd_prepare`. These
  functions streamline the process of building a k-nearest neighbor
  graph, preparing a search graph and querying it.

## rnndescent 0.0.14

### Breaking Changes

- The `bhamming` metric no longer exists as a specialized metric.
  Instead, if you pass a `logical` matrix to `data`, `reference` or
  `query` parameter (depending on the function) and specify
  `metric = "hamming"` you will automatically get the binary-specific
  version of the hamming metric.

- The `hamming` and `bhamming` metrics are now normalized with respect
  to the number of features, to be consistent with the other
  binary-style metrics (and PyNNDescent). If you need the old distances,
  multiply the distance matrix by the number of columns, e.g. do
  something like:

  ``` r

  res <- brute_force_knn(X, metric = "hamming")
  res$dist <- res$dist * ncol(X)
  ```

- The metric `l2sqr` has been renamed `sqeuclidean` to be consistent
  with PyNNDescent.

### New features

- Metrics? We got ’em! The `metric` parameter now accepts a much larger
  number of metrics. See the rdoc for the full list of supported
  metrics. Currently, most of the metrics from PyNNDescent which don’t
  require extra parameters are supported. The number of specialized
  binary metrics has also been expanded.
- New parameter for `rpf_knn` and `rpf_build`: `max_tree_depth` this
  controls the depth of the tree and was set to 100 internally. This
  default has been doubled to 200 and can now be user-controlled. If
  `verbose = TRUE` and the largest leaf in the forest exceeds the
  `leaf_size` parameter, a message warning you about this will be logged
  and indicates that the maximum tree depth has been exceeded.
  Increasing `max_tree_depth` may not be the answer: it’s more likely
  there is something unusual about the distribution of the distances in
  your dataset and a random initialization might be a better use of your
  time.

## rnndescent 0.0.13

### New features

- Sparse data is now supported. Pass a `dgCMatrix` to the `data`,
  `reference` or `query` parameters where you would usually use a dense
  matrix or data frame. `cosine`, `euclidean`, `manhattan`, `hamming`
  and `correlation` are all available, but alternative versions in the
  dense case, e.g. `cosine-preprocess` or the binary-specific `bhamming`
  for dense data is not.
- A new `init` option for `graph_knn_query`: you can now pass an RP
  forest and initialize with that, e.g. from `rpf_build`, or by setting
  `ret_forest = TRUE` on `nnd_knn` or `rpf_knn`. You may want to cut
  down the size of the forest used for initialization with `rpf_filter`
  first, though (a single tree may be enough). This will also use the
  metric data in the forest, so setting `metric` (or `use_alt_metric`)
  in the function itself will be ignored.

### Bug fixes and minor improvements

- If the knn graph you pass to `prepare_search_graph` or to
  `graph_knn_query` contains missing data, this will no longer cause an
  error (it still might not be the best idea though).

## rnndescent 0.0.12

### New features

- New function: `rpf_knn`. Calculates the approximate k-nearest
  neighbors using a random partition forest.
- New function: `rpf_build`. Builds a random partition forest.
- New function: `rpf_knn_query`. Queries a random partition forest
  (built with `rpf_build` to find the approximate nearest neighbors for
  the query points.
- New function: `rpf_filter`. Retains only the best “scoring” trees in a
  forest, where each tree is scored based on how well it reproduces a
  given knn.
- New initialization method for `nnd_knn`: `init = "tree"`. Uses the RP
  Forest initialization method.
- New parameter for `nnd_knn`: `ret_forest`. Returns the search forest
  used if `init = "tree"` so it can be used for future searching or
  filtering.
- New parameter for `nnd_knn`: `init_opts`. Options that can be passed
  to the RP forest initialization (same as in `rpf_knn`).

## rnndescent 0.0.11

### Bug fixes and minor improvements

- Progess report for `nnd_knn` with `n_threads > 0` was reporting double
  the actual number of iterations. This made the progress bar way too
  optimistic.
- A bug with flagging neighbors in 0.0.10 made the nearest neighbor
  descent inefficient.

## rnndescent 0.0.10

### New features

- A change to `metric`: `"cosine"` and `"correlation"` have been renamed
  `"cosine-preprocess"` and `"correlation-preprocess"` respectively.
  This reflects that they do some preprocessing of the data up front to
  make subsequent distance calculations faster. I have endeavored to
  avoid unnecessary allocations or copying in this preprocessing, but
  there is still a chance of more memory usage.
- The `cosine` and `correlation` metrics are still available as an
  option, but now use an implementation that doesn’t do any
  preprocessing. The preprocessing and non-preprocessing version should
  give the same numerical results, give or take some minor numerical
  differences, but when the distance should be zero, the preprocessing
  versions may give values which are slightly different from zero
  (e.g. 1e-7).
- New functions: `correlation_distance`, `cosine_distance`,
  `euclidean_distance`, `hamming_distance`, `l2sqr_distance`,
  `manhattan_distance` for calculating the distance between two vectors,
  which may be useful for more arbitrary distance calculations than the
  nearest neighbor routines here, although they won’t be as efficient
  (they do call the same C++ code, though). The cosine and correlation
  calculations here use the non-preprocessing implementations.
- Generalize `hamming` metric to a standard definition. The old
  implementation of `hamming` metric which worked on binary data only
  was renamed into `bhamming`. (contributed by [Vitalie
  Spinu](https://github.com/vspinu))
- New parameter `obs` has been added to most functions: set `obs = "C"`
  and you can pass the input data in column-oriented format.

### Bug fixes and minor improvements

- The `random_knn` function used to always return each item as its own
  neighbor, so that only `n_nbrs - 1` of the returned neighbors were
  actually selected at random. Even I forgot it did that and it doesn’t
  make a lot of sense, so now you really do just get back `n_nbrs`
  random selections.
- If providing pre-calculated neighbors as the `init` parameter to
  `nnd_knn` or `graph_knn_query`: previously, if `k` was specified and
  larger than the number of neighbors included in `init`, this gave an
  error. Now, `init` will be augmented with random neighbors to reach
  the desired `k`. This could be useful as a way to “restart” a neighbor
  search from a better-than-random location if `k` has been found to
  have been too small initially. Note that the random selection does not
  take into account the identities of the already chosen neighbors, so
  duplicates may be included in the augmented result, which will reduce
  the effective size of the initialized number of neighbors.
- Removed the `block_size` and `grain_size` parameters from functions.
  These were related to the amount of work done per thread, but it’s not
  obvious to an outside user how to set these.
- Most long-running computations should update any progress indicators
  more frequently (if `verbose = TRUE`) and respond to user-requested
  cancellation.

## rnndescent 0.0.9 (20 June 2021)

### New features

- `nnd_knn_query` has been renamed to `graph_knn_query` and now more
  closely follows the current pynndescent graph search method (including
  backtracking search).
- New function: `prepare_search_graph` for preparing a search graph from
  a neighbor graph for use in `graph_knn_query`, by using reverse
  nearest neighbors, occlusion pruning and truncation.
- Sparse graphs are supported as input to `graph_knn_query`.

## rnndescent 0.0.8 (10 October 2020)

There was a major rewrite of the internal organization of the C++ to be
less R-specific.

### Minor License Change

The license for rnndescent has changed from GPLv3 to GPLv3 or later.

### New features

- New metric: `"correlation"`. This is (1 minus) the Pearson
  correlation.
- New function: `k_occur` which counts the k-occurrences of each item in
  the `idx` matrix, which is the number of times an item appears in the
  k-nearest neighbor list in the dataset. The distribution of the
  k-occurrences can be used to diagnose the “hubness” of a dataset.
  Items with a large k-occurrence (\>\> k, e.g. 10k), may indicate low
  accuracy of the approximate nearest neighbor result.

## rnndescent 0.0.7 (1 March 2020)

### Bug fixes and minor improvements

To avoid undefined behavior issues, rnndescent now uses an internal
implementation of RcppParallel’s `parallelFor` loop that works with
`std::thread` and does not load Intel’s TBB library.

## rnndescent 0.0.6 (29 November 2019)

### Bug fixes and minor improvements

- For some reason, I thought it would be ok to use the `dqrng` sample
  routines from inside a thread, despite it clearly using the R API
  extensively. It’s not ok and causes lots of crashes. There is now a
  re-implementation of `dqrng`’s sample routines using plain
  `std::vector`s in `src/rnn_sample.h`. That file is licensed under the
  AGPL (`rnndescent` as a whole remains GPL3).

## rnndescent 0.0.5 (23 November 2019)

### New features

- New function: `merge_knn`, to combine two nearest neighbor graphs.
  Useful for combining the results of multiple runs of `nnd_knn` or
  `random_knn`. Also, `merge_knnl`, which operates on a list of multiple
  neighbor graphs, and can provide a speed up over `merge_knn` if you
  don’t mind storing multiple graphs in memory at once.

### Bug fixes and minor improvements

- There was a thread-locking issue to do with converting R matrices to
  the internal heap data structure that affected `nnd_knn` with
  `n_threads > 1` and `random_knn` with `n_threads > 1` and
  `order_by_distance = TRUE`.
- Potential minor speed improvement for `nnd_knn` with `n_threads > 1`
  due to the use of a mutex pool.

## rnndescent 0.0.4 (21 November 2019)

Mainly an internal clean-up to reduce duplication.

### Bug fixes and minor improvements

- By default, `nnd_knn` and `nnd_knn_query` use the same progress bar as
  the brute force and random neighbor functions. Bring back the old
  per-iteration logging that also showed the current distance sum of the
  knn with the `progress = "dist"` option.
- For `random_knn` and `random_knn_query`, when
  `order_by_distance = TRUE` and `n_threads > 0`, the final sorting of
  the knn graph will be multi-threaded.
- Initialization of the nearest neighbor descent data structures are
  also multi-threaded if `n_threads > 0`.
- Progress bar updating and cancellation should now be more consistent
  and less likely to cause hanging and crashing across the different
  methods.
- Using Cosine and Hamming distance may take up less memory or run a bit
  faster.

## rnndescent 0.0.3 (15 November 2019)

### New features

- There are now “query” versions of the three functions: `nnd_knn_query`
  being the most useful, but `brute_force_knn_query` and
  `random_knn_query` are also available. This allows for `query` data to
  search `reference` data, i.e. the returned indices and distances are
  relative to the `reference` data, not any other member of `query`.
  These methods are also available in multi-threaded mode, and
  `nnd_knn_query` has a low and high memory version.

### Bug fixes and minor improvements

- Incremental search in nearest neighbor descent didn’t work correctly,
  because retained new neighbors were marked as new rather than old.
  This made the search repeat distance calculations unnecessarily.
- Heap initialization ignored existing distances in the input distance
  matrix.
- The `l2` metric has been renamed to `l2sqr` to more accurately reflect
  what it is: the square of the L2 (Euclidean) metric.
- New option `use_alt_metric`. Set to `FALSE` if you don’t want
  alternative, faster metrics (which keep the distance ordering of
  `metric`) to be used in internal calculations. Currently only applies
  to `metric = "euclidean"`, where the squared Euclidean distance is
  used internally. Only worth setting this to `FALSE` if you think the
  alternative is causing numerical issues (which is a bug, so please
  report it!).
- Random and brute force methods will make use of alternative metrics.
- New option `block_size` for parallel methods, which determines the
  amount of work done in parallel before checking for user interrupt
  request and updating any progress.
- `random_knn` now returns its results in sorted order. You can turn
  this off with `order_distances = FALSE`, if you don’t need the sorting
  (e.g. you are using the results as input to something else).
- Progress bars for the `brute_force` and `random` methods should now be
  correct.

## rnndescent 0.0.2 (7 November 2019)

### New features

- Brute force nearest neighbor function has been renamed to
  `brute_force_knn`.
- Random nearest neighbors has been renamed to `random_knn`.
- Brute force and random nearest neighbors are now interruptible.
- Progress bar will be shown if `verbose = TRUE`.
- `fast_rand` option has been removed, as it only applied to
  single-threading, and had a negligible effect.

Also, a number of changes inspired by recent work in
<https://github.com/lmcinnes/pynndescent>:

- The parallel nearest neighbor descent should now be faster.
- The `rho` sampling parameter has been removed. The size of the
  candidates (general neighbors) list is now controlled entirely by
  `max_candidates`.
- Default `max_candidates` has been reduced to 20.
- The `use_set` logical flag has been replaced by `low_memory`, which
  has the opposite meaning. It now also works when using multiple
  threads. While it follows the pynndescent implementation, it’s still
  experimental, so `low_memory = TRUE` by default for the moment.
- The `low_memory = FALSE` implementation for `n_threads = 0`
  (originally equivalent to `use_set = TRUE`) is faster.
- New parameter `block_size`, which balances interleaving of queuing
  updates versus applying them to the current graph.

### Bug fixes and minor improvements

- In the incremental search, the neighbors were marked as having been
  selected for the new candidate list even if they were later removed
  due to the finite size of the candidates heap. Now, only those indices
  that are still retained after candidate building are marked as new.
- Improved man pages (examples plus link to nearest neighbor descent
  reference).
- Removed dependency on Boost headers.

## rnndescent 0.0.1 (27 October 2019)

- Initial release.

### New features

- Nearest Neighbor Descent with the following metrics: Euclidean,
  Cosine, Manhattan, Hamming.
- Support for multi-threading with RcppParallel.
- Initialization with random neighbors.
- Brute force nearest neighbor calculation.
