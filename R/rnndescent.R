# API ---------------------------------------------------------------------

#' Build approximate nearest neighbors index and neighbor graph
#'
#' This function builds an approximate nearest neighbors graph with convenient
#' defaults, then prepares the index for querying new data, for later use with
#' [rnnd_query()]. For more control over the process, please see the other
#' functions in the package.
#'
#' By default, Random Projection Forests (Dasgupta and Freund, 2008) provide
#' the initial neighbors and Nearest Neighbor Descent (Dong and co-workers,
#' 2011) refines the graph. Index preparation uses
#' the graph diversification method of Harwood and Drummond (2016).
#'
#' @param data Matrix of `n` items to generate neighbors for, with observations
#'   in the rows and features in the columns. Optionally, input can be passed
#'   with observations in the columns, by setting `obs = "C"`, which should be
#'   more efficient. Possible formats are [base::data.frame()], [base::matrix()]
#'   or [Matrix::sparseMatrix()]. Sparse matrices should be in `dgCMatrix`
#'   format. Dataframes will be converted to `numerical` matrix format
#'   internally, so if your data columns are `logical` and intended to be used
#'   with the specialized binary `metric`s, you should convert it to a logical
#'   matrix first (otherwise you will get the slower dense numerical version).
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param k Number of neighbors per observation in the training graph.
#'   Defaults to 30. With a supplied graph, set `k = NULL` to use the
#'   number of columns in its index matrix. Choose a width close to the number of
#'   neighbors you expect to retrieve. Each query can request a different `k`.
#' @template metric
#' @param use_alt_metric If `TRUE`, use alternative scores such as squared
#'   Euclidean distance internally and return distances in the requested metric.
#'   With `metric = "jaccard"` and a dense logical matrix, construction uses
#'   ordinary packed Jaccard.
#'   Queries on the resulting Jaccard index use log scoring by default.
#'   Set `use_alt_metric = FALSE` to use ordinary Jaccard for queries.
#' @param init How to initialize the training graph. The default, `"tree"`,
#'   finds candidate neighbors with a random projection forest using `margin`.
#'   Use `"rand"` for random neighbors, or supply an index matrix or a graph
#'   list with an `idx` matrix and optional `dist` matrix of the same size.
#'   Supply one row per observation, nearest first. Keep each distance with
#'   its index and use the requested `metric`. Omit `dist` to calculate it.
#'   All indices are checked. Only the first `k` columns supply starting
#'   neighbors, even if later columns contain closer neighbors. Each pair
#'   is considered in both directions, so another row can supply a neighbor
#'   before the first iteration. Random neighbors fill any remaining slots.
#' @param n_trees The number of trees to use in the RP forest. A larger number
#'   will give more accurate results at the cost of a longer computation time.
#'   The default of `NULL` means that the number is chosen based on the number
#'   of observations in `data`. Only used if `init = "tree"`.
#' @param leaf_size Target maximum number of observations in a tree leaf.
#'   Defaults to the larger of 10 and `k`. Only used if `init = "tree"`.
#' @param max_tree_depth The maximum depth of the tree to build (default = 200).
#'   If the maximum tree depth is exceeded then the leaf size of a tree may
#'   exceed `leaf_size` which can result in a large number of neighbor distances
#'   being calculated. If `verbose = TRUE` a message will be logged to indicate
#'   that the leaf size is large. However, increasing the `max_tree_depth` may
#'   not help: it may be that there is something unusual about the distribution
#'   of your data set under your chose `metric` that makes a tree-based
#'   initialization inappropriate. Only used if `init = "tree"`.
#' @inheritParams rpf_knn
#' @param n_iters Number of iterations of nearest neighbor descent to carry out.
#'   By default, this will be chosen based on the number of observations in
#'   `data`.
#' @param max_candidates Maximum number of candidate neighbors to try for each
#'   item in each iteration. Use relative to `k` to emulate the "rho"
#'   sampling parameter in the nearest neighbor descent paper. By default, this
#'   is set to `k` or `60`, whichever is smaller. When `n_iters` is positive,
#'   `max_candidates` cannot exceed the number of observations. With
#'   `n_iters = 0`, no candidate heaps are allocated.
#' @param delta The minimum relative change in the neighbor graph allowed before
#'   early stopping. Should be a value between 0 and 1. The smaller the value,
#'   the smaller the amount of progress between iterations is allowed. Default
#'   value of `0.001` means that at least 0.1% of the neighbor graph must
#'   be updated at each iteration.
#' @param low_memory Set to `FALSE` to cache comparisons during refinement
#'   at the cost of extra memory. The default (`TRUE`) can skip pairs
#'   already compared in tree leaves on some builds. Compare complete
#'   calls on your data to see which setting is faster.
#' @param weight_by_degree If `TRUE`, then candidates for the local join are
#'   weighted according to their in-degree, so that if there are more than
#'   `max_candidates` in a candidate list, candidates with a smaller degree are
#'   favored for retention. This prevents items with large numbers of edges
#'   crowding out other items and for high-dimensional data is likely to provide
#'   a small improvement in accuracy. Because this incurs a small extra cost of
#'   counting the degree of each node, and because it tends to delay early
#'   convergence, by default this is `FALSE`.
#' @param n_search_trees The number of trees to keep for query initialization.
#'   The default is `1`. For dense numeric Euclidean data with
#'   `init = "tree"` and explicit margins, a single search tree uses balanced
#'   splits informed by the neighbor graph. Otherwise, the retained trees
#'   come from the random projection forest used for graph initialization,
#'   when available.
#' @inheritParams prepare_search_graph
#' @param n_threads Number of threads to use.
#' @param verbose If `TRUE`, log information to the console.
#' @param progress Determines the type of progress information logged during the
#'   nearest neighbor descent stage when `verbose = TRUE`. Options are:
#'   * `"bar"`: a simple text progress bar.
#'   * `"dist"`: the sum of the distances in the approximate knn graph at the
#'     end of each iteration.
#' @param obs Set to `"R"` (the default) for observations in rows or
#'   `"C"` for observations in columns. Some tree builds can read a plain
#'   double matrix directly by row. If you transpose the data to try
#'   `"C"`, include that step when comparing run times.
#' @return the approximate nearest neighbor index, a list containing:
#'    * `graph` the k-nearest neighbor graph, a list containing:
#'        * `idx` an n by k matrix containing the nearest neighbor indices.
#'        * `dist` an n by k matrix containing the nearest neighbor distances.
#'    * Other list items are intended only for internal use by other functions
#'    such as [rnnd_query()].
#'
#'   The index includes the reference data and can be saved with
#'   [base::saveRDS()] and restored with [base::readRDS()]. If you only
#'   need it for queries, you can remove `graph` before saving it.
#' @section Precision and reproducibility:
#' Numeric coordinates and distances are stored in single precision during
#' the search, so nearly equal distances can tie. Parallel neighbor descent
#' can produce different graphs even with the same seed and thread count.
#' For more reproducible results, set the seed and use `n_threads = 0`.
#' @seealso [rnnd_query()], [rnnd_prepare()]
#' @examples
#' iris_even <- iris[seq_len(nrow(iris)) %% 2 == 0, ]
#' iris_odd <- iris[seq_len(nrow(iris)) %% 2 == 1, ]
#'
#' # Find 4 (approximate) nearest neighbors using Euclidean distance
#' iris_even_index <- rnnd_build(iris_even, k = 4)
#' iris_odd_nbrs <- rnnd_query(index = iris_even_index, query = iris_odd, k = 4)
#'
#' @references
#' Dasgupta, S., & Freund, Y. (2008, May).
#' Random projection trees and low dimensional manifolds.
#' In *Proceedings of the fortieth annual ACM symposium on Theory of computing*
#' (pp. 537-546).
#' \doi{10.1145/1374376.1374452}.
#'
#' Dong, W., Moses, C., & Li, K. (2011, March).
#' Efficient k-nearest neighbor graph construction for generic similarity
#' measures.
#' In *Proceedings of the 20th international conference on World Wide Web*
#' (pp. 577-586).
#' ACM.
#' \doi{10.1145/1963405.1963487}.
#'
#' Harwood, B., & Drummond, T. (2016).
#' Fanng: Fast approximate nearest neighbour graphs.
#' In *Proceedings of the IEEE Conference on Computer Vision and Pattern
#' Recognition*
#' (pp. 5713-5722).
#' @export
rnnd_build <- function(
  data,
  k = 30,
  metric = "euclidean",
  use_alt_metric = TRUE,
  init = "tree",
  n_trees = NULL,
  leaf_size = NULL,
  max_tree_depth = 200,
  margin = "auto",
  n_iters = NULL,
  delta = 0.001,
  max_candidates = NULL,
  low_memory = TRUE,
  weight_by_degree = FALSE,
  n_search_trees = 1,
  pruning_degree_multiplier = 1.5,
  diversify_prob = 1.0,
  prune_reverse = FALSE,
  n_threads = 0,
  verbose = FALSE,
  progress = "bar",
  obs = "R"
) {
  obs <- match.arg(toupper(obs), c("C", "R"))
  n_threads <- check_n_threads(n_threads)
  n_search_trees <- check_count(n_search_trees, "n_search_trees")
  check_search_graph_controls(
    diversify_prob,
    pruning_degree_multiplier,
    prune_reverse
  )
  data <- x2m(data, obs)
  # Classed inputs can dispatch their own transpose method.
  if (obs == "R" && is.object(data)) {
    data <- Matrix::t(data)
    obs <- "C"
  }

  init <- normalize_nnd_init(init)
  use_hub_tree <- n_search_trees == 1L &&
    identical(metric, "euclidean") &&
    is.matrix(data) &&
    is.numeric(data) &&
    identical(init, "tree") &&
    (is.null(margin) || find_margin_method(margin, metric, data) == "explicit")

  init_args <- list(
    n_trees = n_trees,
    leaf_size = leaf_size,
    max_tree_depth = max_tree_depth,
    margin = margin
  )
  data <- descent_input(data, obs, metric, init, init_args, !use_hub_tree)
  row_graph <- data$rows
  data <- data$matrix
  index <- nnd_knn_prepared(
    data,
    k = k,
    metric = metric,
    use_alt_metric = use_alt_metric,
    init = init,
    init_args = init_args,
    ret_forest = !use_hub_tree,
    row_graph = row_graph,
    n_iters = n_iters,
    delta = delta,
    max_candidates = max_candidates,
    low_memory = low_memory,
    weight_by_degree = weight_by_degree,
    n_threads = n_threads,
    verbose = verbose,
    progress = progress
  )

  index <- list(
    graph = list(idx = index$idx, dist = index$dist),
    forest = index$forest
  )

  index$prep <- list(
    pruning_degree_multiplier = pruning_degree_multiplier,
    diversify_prob = diversify_prob,
    n_search_trees = n_search_trees,
    prune_reverse = prune_reverse,
    is_prepared = FALSE
  )

  # A row-oriented build can delay the index transpose until after descent.
  if (row_graph) {
    data <- base::t(data)
  }
  index$data <- data
  index$original_metric <- metric
  index$use_alt_metric <- use_alt_metric

  if (use_hub_tree) {
    tsmessage("Building balanced hub tree for query initialization")
    degree <- rnn_reverse_nbr_size(
      index$graph$idx,
      ncol(index$graph$idx),
      ncol(index$data)
    )
    search_forest <- rnn_hub_forest_build(
      index$data,
      degree = degree,
      metric = if (use_alt_metric) "sqeuclidean" else "euclidean",
      leaf_size = if (is.null(leaf_size)) max(10, k) else leaf_size,
      max_tree_depth = max_tree_depth,
      n_threads = n_threads
    )
    index$search_forest <- set_forest_data(
      search_forest,
      use_alt_metric,
      metric,
      FALSE
    )
  } else if (!is.null(index$forest)) {
    index$search_forest <-
      rpf_filter(
        nn = index$graph,
        forest = index$forest,
        n_trees = index$prep$n_search_trees,
        n_threads = n_threads,
        verbose = verbose
      )
  }

  search_graph <- prepare_search_graph_impl(
    data = index$data,
    graph = index$graph,
    metric = index$original_metric,
    use_alt_metric = index$use_alt_metric,
    diversify_prob = index$prep$diversify_prob,
    pruning_degree_multiplier = index$prep$pruning_degree_multiplier,
    prune_reverse = index$prep$prune_reverse,
    n_threads = n_threads,
    verbose = verbose
  )
  index$prep$is_prepared <- TRUE
  index$search_graph <- search_graph

  # RP Forests can be large so after preparation we delete this
  index$forest <- NULL
  index
}

#' Prepare an index for repeated queries
#'
#' Copy an index into native memory once and pass the returned handle to
#' [rnnd_query()] for repeated queries. Dense numeric indexes
#' support the dense metrics with an explicit search forest. Dense logical
#' indexes support packed binary metrics with an implicit search forest.
#' Sparse indexes support the sparse metrics with either explicit or implicit
#' search forests.
#'
#' @param index An index from [rnnd_build()].
#' @param search_forest If `NULL`, use the search forest stored in `index`.
#'   Supply a forest from [rpf_build()] to change the number of trees, leaf
#'   size or tree depth without rebuilding the graph, or to prepare an index
#'   built without trees. Use the same reference data in the same order and
#'   the same `metric` as the index. The forest's `use_alt_metric` setting
#'   applies to the search.
#' @param compact If `TRUE`, use an extra 8-bit copy of the reference data
#'   to search the graph. Available for dense numeric indexes built with
#'   `metric = "cosine"` and at most 133,144 features. Defaults to `FALSE`.
#' @return A prepared index handle for use in the current R session.
#' @details
#' The handle owns a snapshot of the reference, search graph and forest. Changes
#' to the original index require a new call to `rnnd_prepare()`. Garbage
#' collection releases the native memory when the handle is no longer in use.
#' Unloading the package also releases the snapshot and invalidates the handle.
#' To use the index in another session, save the original index and prepare it
#' again after loading it.
#'
#' If a distance correction affects a saved index, rebuild it from the
#' original data with [rnnd_build()]. See the upgrade notes in NEWS for
#' Spearman, correlation, Hellinger and cosine distances.
#' Supplying a new forest leaves the old search graph in place.
#'
#' Preparation applies any metric-specific reference preprocessing once.
#' For dense `"spearmanr"`, the native snapshot stores reference ranks and
#' queries rank their features once for distance scoring. Dense logical
#' preparation packs the reference once and packs only the incoming queries
#' on subsequent calls. By default, traversal uses the same distance kernels as
#' ordinary queries. Floating-point rounding can differ for dense numeric
#' indexes and may affect the ordering of near ties.
#'
#' Consider `compact = TRUE` for repeated batches of cosine queries, especially
#' at higher recall (for example, `epsilon = 0.2`). Preparing the extra copy
#' takes time and uses one additional byte per reference value plus four bytes
#' per observation. For a single batch, the default is usually faster.
#'
#' Compact search uses the original data to choose starting neighbors and
#' recompute cosine distances for the final candidates. It can return different
#' neighbors. The number of candidates grows with the requested `k`, so you can
#' reuse one handle for different values of `k`. Check recall on a sample of
#' your queries as described in [rnnd_query()].
#' @seealso [rnnd_query()], [rnnd_build()], [rpf_build()]
#' @examples
#' reference <- iris[1:75, 1:4]
#' query <- iris[76:80, 1:4]
#' index <- rnnd_build(reference, k = 5)
#' prepared <- rnnd_prepare(index)
#' rnnd_query(prepared, query, k = 5)
#'
#' # Try two search trees on the same graph.
#' forest <- rpf_build(reference, n_trees = 2, leaf_size = 15)
#' prepared2 <- rnnd_prepare(index, search_forest = forest)
#' rnnd_query(prepared2, query, k = 5)
#'
#' # Prepare once for repeated cosine queries.
#' cosine_index <- rnnd_build(reference, k = 15, metric = "cosine")
#' compact <- rnnd_prepare(cosine_index, compact = TRUE)
#' rnnd_query(compact, query, k = 15, epsilon = 0.2)
#' @export
rnnd_prepare <- function(index, search_forest = NULL, compact = FALSE) {
  if (!is.list(index)) {
    stop("index must be an index from rnnd_build()")
  }
  if (!isTRUE(compact) && !isFALSE(compact)) {
    stop("compact must be TRUE or FALSE")
  }
  reference <- index$data
  forest <- if (is.null(search_forest)) index$search_forest else search_forest
  sparse <- is_sparse(reference)
  logical_index <- is.matrix(reference) && is.logical(reference)
  if (sparse) {
    reference <- x2m(reference, "C", "reference")
    if (ncol(reference) == 0L) {
      stop("rnnd_prepare() requires a nonempty sparse index")
    }
  } else if (
    !is.matrix(reference) ||
      is.object(reference) ||
      !(logical_index || is.double(reference) || is.integer(reference)) ||
      length(reference) == 0L
  ) {
    if (logical_index) {
      stop("rnnd_prepare() requires a nonempty dense logical index")
    }
    stop("rnnd_prepare() requires a nonempty dense numeric index")
  }
  margins <- if (sparse) {
    c("explicit", "implicit")
  } else if (logical_index) {
    "implicit"
  } else {
    "explicit"
  }
  forest_type <- if (sparse) {
    "sparse"
  } else if (logical_index) {
    "implicit logical"
  } else {
    "explicit dense"
  }
  if (
    !is.list(forest) ||
      !isTRUE(is_rpforest(forest)) ||
      !isTRUE(forest$margin %in% margins)
  ) {
    stop("rnnd_prepare() requires a compatible ", forest_type, " search forest")
  }
  check_index_forest_metric(index, forest)
  metric <- forest$original_metric
  actual_metric <- forest_scoring_metric(forest)
  if (compact && (sparse || logical_index || actual_metric != "cosine")) {
    stop("compact = TRUE requires a dense numeric cosine index")
  }
  use_alt_metric <- forest$use_alt_metric
  if (
    !identical(
      actual_metric,
      get_actual_metric(use_alt_metric, metric, reference, FALSE)
    )
  ) {
    stop(
      "rnnd_prepare() requires a compatible ",
      forest_type,
      " search forest metric"
    )
  }
  metric_correction <- if (use_alt_metric && metric != actual_metric) metric
  check_rpforest_matches_reference(
    forest,
    ncol(reference),
    nrow(reference),
    sparse
  )
  graph <- check_reference_graph_size(index$search_graph, ncol(reference))
  graph <- if (is.list(graph)) graph_to_list(graph) else tcsparse_to_list(graph)
  if (sparse) {
    return(structure(
      rnn_prepare_sparse_index(
        reference@i,
        reference@p,
        reference@x,
        nrow(reference),
        graph,
        forest,
        actual_metric
      ),
      class = c(
        "rnndescent_prepared_sparse_index",
        "rnndescent_prepared_index"
      ),
      metric_correction = metric_correction
    ))
  }
  if (logical_index) {
    return(structure(
      rnn_prepare_logical_index(reference, graph, forest, actual_metric),
      class = c(
        "rnndescent_prepared_logical_index",
        "rnndescent_prepared_index"
      ),
      metric_correction = metric_correction
    ))
  }
  structure(
    rnn_prepare_dense_index(reference, graph, forest, actual_metric, compact),
    class = "rnndescent_prepared_index",
    metric_correction = metric_correction
  )
}

query_prepared_index <- function(
  index,
  query,
  k,
  epsilon,
  max_search_fraction,
  n_threads,
  verbose,
  return_distances
) {
  sparse <- inherits(index, "rnndescent_prepared_sparse_index")
  logical_index <- inherits(index, "rnndescent_prepared_logical_index")
  if (sparse) {
    k <- check_count(k, "k", max = .Machine$integer.max)
    if (!is_sparse(query)) {
      stop("Prepared sparse indexes require a sparse query")
    }
  } else if (logical_index) {
    if (!is.matrix(query) || !is.logical(query)) {
      stop("Prepared logical indexes require a dense logical query")
    }
    k <- check_count(k, "k", max = .Machine$integer.max)
  } else {
    if (!is.matrix(query) || !(is.double(query) || is.integer(query))) {
      stop("Prepared indexes require a dense numeric query")
    }
    k <- check_count(k, "k", max = .Machine$integer.max)
  }
  metric <- attr(index, "metric_correction", exact = TRUE)
  convert_seed_distances <- if (!is.null(metric)) {
    function(dist) {
      apply_alt_metric_uncorrection(
        metric,
        apply_alt_metric_correction(metric, dist)
      )
    }
  }
  result <- if (sparse) {
    rnn_query_prepared_sparse(
      index,
      query@i,
      query@p,
      query@x,
      nrow(query),
      k,
      epsilon,
      max_search_fraction,
      n_threads,
      verbose,
      convert_seed_distances,
      return_distances
    )
  } else if (logical_index) {
    rnn_query_prepared_logical(
      index,
      query,
      k,
      epsilon,
      max_search_fraction,
      n_threads,
      verbose,
      convert_seed_distances,
      return_distances
    )
  } else {
    rnn_query_prepared(
      index,
      query,
      k,
      epsilon,
      max_search_fraction,
      n_threads,
      verbose,
      convert_seed_distances,
      return_distances
    )
  }
  if (return_distances && !is.null(metric)) {
    result$dist <- apply_alt_metric_correction(metric, result$dist)
  }
  result
}

#' Query an index for approximate nearest neighbors
#'
#' Takes a nearest neighbor index produced by [rnnd_build()] and uses it to
#' find the nearest neighbors of a query set of observations, using a
#' back-tracking search with the search size determined by the method of
#' Iwasaki and Miyazaki (2018). For further control over the search effort, the
#' number of distance calculations during graph traversal can also be bounded,
#' similar to the method of Harwood and Drummond (2016).
#'
#' @param index A nearest neighbor index produced by
#'   [rnnd_build()] or a prepared index from
#'   [rnnd_prepare()]. Prepared sparse indexes require sparse
#'   query data. Prepared dense logical indexes require dense logical query
#'   data.
#' @param query Matrix of `n` query items, with observations in the rows and
#'   features in the columns. Optionally, the data may be passed with the
#'   observations in the columns, by setting `obs = "C"`, which should be more
#'   efficient. Possible formats are [base::data.frame()], [base::matrix()]
#'   or [Matrix::sparseMatrix()]. Sparse matrices should be in `dgCMatrix`
#'   format. Dataframes will be converted to `numerical` matrix format
#'   internally, so if your data columns are `logical` and intended to be used
#'   with the specialized binary `metric`s, you should convert it to a logical
#'   matrix first (otherwise you will get the slower dense numerical version).
#'   The reference and query data must both be sparse or both be dense.
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param k Number of nearest neighbors to return. With a supplied matrix or
#'   graph in `init`, set `k = NULL` to use its width.
#' @inheritParams graph_knn_query
#' @param n_threads Number of threads to use.
#' @param init Starting neighbors for each query. By default an ordinary
#'   index uses its stored search forest, or random neighbors if it has no
#'   forest. To choose the starting points, supply a matrix of reference
#'   indices, a graph list with `idx` and optional `dist`, or a compatible
#'   random projection forest. Build the forest with the same reference data
#'   in the same order and the same `metric` as the index. The forest's
#'   `use_alt_metric` setting applies to the search.
#'   For a matrix or graph, supply one row per
#'   query, nearest first. Only the first `k` columns are used, even when
#'   `dist` is supplied. See [graph_knn_query()] for details.
#'   A prepared index requires `init = NULL`. Choose its forest when
#'   calling [rnnd_prepare()].
#' @param verbose If `TRUE`, log information to the console.
#' @param obs Set to `"R"` (the default) for one query per row or `"C"` for
#'   one query per column. A supplied neighbor matrix still has one row
#'   per query.
#' @inherit graph_knn_query return
#' @details
#' For a handle prepared with `compact = TRUE` in [rnnd_prepare()],
#' `max_search_fraction` limits graph traversal. The final cosine distance
#' calculations are separate from this budget. A zero budget returns the
#' same starting neighbors as ordinary preparation with the same seeds.
#'
#' To estimate recall, run [brute_force_knn_query()] on a sample of your
#' queries using the full reference data, the same metric and the same `k`.
#' Compare the two results for those queries with [neighbor_overlap()].
#' Both searches convert numeric inputs to single precision. For dense
#' correlation and Hellinger searches, brute force normalizes those inputs
#' in double precision. If several neighbors tie for the last place, the
#' two searches can return different neighbors at the same distance.
#' @seealso [rnnd_prepare()] and the
#'   [Fashion MNIST example](https://jlmelville.github.io/rnndescent/articles/fmnist-example.html#neighbor-search).
#' @examples
#' iris_even <- iris[seq_len(nrow(iris)) %% 2 == 0, ]
#' iris_odd <- iris[seq_len(nrow(iris)) %% 2 == 1, ]
#'
#' iris_even_index <- rnnd_build(iris_even, k = 4)
#' iris_odd_nbrs <- rnnd_query(index = iris_even_index, query = iris_odd, k = 4)
#' exact <- brute_force_knn_query(iris_odd, iris_even, k = 4)
#' neighbor_overlap(iris_odd_nbrs, exact)
#'
#' # Get just the reference indices for each query.
#' ids <- rnnd_query(iris_even_index, iris_odd, k = 4, return_distances = FALSE)
#'
#' @references
#' Harwood, B., & Drummond, T. (2016).
#' Fanng: Fast approximate nearest neighbour graphs.
#' In *Proceedings of the IEEE Conference on Computer Vision and Pattern
#' Recognition*
#' (pp. 5713-5722).
#'
#' Iwasaki, M., & Miyazaki, D. (2018).
#' Optimization of indexing based on k-nearest neighbor graph for proximity
#' search in high-dimensional data.
#' *arXiv preprint* *arXiv:1810.07355*.
#' <https://arxiv.org/abs/1810.07355>
#' @export
rnnd_query <-
  function(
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
  ) {
    obs <- match.arg(toupper(obs), c("C", "R"))
    n_threads <- check_n_threads(n_threads)
    prepared <- inherits(index, "rnndescent_prepared_index")
    if (!prepared && is.null(init) && !is.null(index$search_forest)) {
      init <- index$search_forest
    }

    query <- x2m(query, obs, "query")
    if (obs == "R") {
      query <- Matrix::t(query)
    }
    check_query_search_controls(epsilon, max_search_fraction, return_distances)
    if (prepared) {
      if (!is.null(init)) {
        stop("init must be NULL when querying a prepared index")
      }
      return(query_prepared_index(
        index,
        query,
        k,
        epsilon,
        max_search_fraction,
        n_threads,
        verbose,
        return_distances
      ))
    }
    check_sparse(index$data, query)
    has_forest <- is.list(init) && is_rpforest(init)
    if (has_forest) {
      check_index_forest_metric(index, init)
    }
    reference <- index$data
    check_reference_during_copy <- can_validate_reference_on_copy(
      reference,
      index$original_metric,
      init
    )
    if (!check_reference_during_copy) {
      reference <- x2m(reference, "C", "reference")
    }
    check_matching_features(reference, query, "C")
    search <- function(prepared_query = NULL) {
      graph_knn_query_impl(
        query = query,
        reference = reference,
        reference_graph = index$search_graph,
        k = k,
        metric = index$original_metric,
        init = init,
        epsilon = epsilon,
        max_search_fraction = max_search_fraction,
        use_alt_metric = index$use_alt_metric,
        n_threads = n_threads,
        verbose = verbose,
        return_distances = return_distances,
        check_reference_during_copy = check_reference_during_copy,
        prepared_query = prepared_query
      )
    }
    if (has_forest) {
      return(rnn_with_prepared_query(search))
    }
    search()
  }


check_index_forest_metric <- function(index, forest) {
  metric <- forest$original_metric
  if (
    !is.character(metric) ||
      length(metric) != 1L ||
      is.na(metric) ||
      !identical(metric, index$original_metric)
  ) {
    stop("The search forest and index must use the same metric")
  }
}

# A native copy can validate the reference only if it is the first consumer.
# Random initialization and indices without distances may score it earlier.
can_validate_reference_on_copy <- function(reference, metric, init) {
  if (
    !is.matrix(reference) ||
      !is.double(reference) ||
      is.object(reference) ||
      length(reference) == 0L ||
      !is.list(init) ||
      is.object(init) ||
      !(identical(metric, "euclidean") || identical(metric, "cosine"))
  ) {
    return(FALSE)
  }
  if (is_rpforest(init)) {
    if (!identical(init$margin, "explicit")) {
      return(FALSE)
    }
    if (identical(metric, "cosine")) {
      return(
        identical(init$actual_metric, "cosine") ||
          identical(init$actual_metric, "alternative-cosine")
      )
    }
    return(
      identical(init$actual_metric, "sqeuclidean") ||
        identical(init$actual_metric, "euclidean")
    )
  }
  identical(metric, "euclidean") && !is.null(init$idx) && !is.null(init$dist)
}

#' Find approximate nearest neighbors
#'
#' This function builds an approximate nearest neighbors graph of the provided
#' data using convenient defaults. It does not return an index for later
#' querying, to speed the graph construction and reduce the size and complexity
#' of the return value.
#'
#' By default, Random Projection Forests (Dasgupta and Freund, 2008) provide
#' the initial neighbors and Nearest Neighbor Descent (Dong and co-workers,
#' 2011) refines the graph. If you want to query new data, use [rnnd_build()]
#' to keep the search index as well.
#'
#' @inheritParams rnnd_build
#' @inheritSection rnnd_build Precision and reproducibility
#' @param k Number of neighbors per observation. Defaults to 30. With an
#'   initial graph, set `k = NULL` to use the width of its index matrix.
#' @param use_alt_metric If `TRUE`, use alternative scores such as squared
#'   Euclidean distance internally and return distances in the requested metric.
#'   With `metric = "jaccard"` and a dense logical matrix, construction uses
#'   ordinary packed Jaccard.
#' @return A neighbor graph with two matrices and one row per observation.
#'   * `idx` contains the 1-based indices of the neighbors.
#'   * `dist` contains their distances in the requested metric.
#' @seealso [rnnd_build()], [rnnd_query()]
#' @examples
#'
#' # Find 4 (approximate) nearest neighbors using Euclidean distance
#' iris_knn <- rnnd_knn(iris, k = 4)
#'
#' @references
#' Dasgupta, S., & Freund, Y. (2008, May).
#' Random projection trees and low dimensional manifolds.
#' In *Proceedings of the fortieth annual ACM symposium on Theory of computing*
#' (pp. 537-546).
#' \doi{10.1145/1374376.1374452}.
#'
#' Dong, W., Moses, C., & Li, K. (2011, March).
#' Efficient k-nearest neighbor graph construction for generic similarity
#' measures.
#' In *Proceedings of the 20th international conference on World Wide Web*
#' (pp. 577-586).
#' ACM.
#' \doi{10.1145/1963405.1963487}.
#'
#' @export
rnnd_knn <- function(
  data,
  k = 30,
  metric = "euclidean",
  use_alt_metric = TRUE,
  init = "tree",
  n_trees = NULL,
  leaf_size = NULL,
  max_tree_depth = 200,
  margin = "auto",
  n_iters = NULL,
  delta = 0.001,
  max_candidates = NULL,
  weight_by_degree = FALSE,
  low_memory = TRUE,
  n_threads = 0,
  verbose = FALSE,
  progress = "bar",
  obs = "R"
) {
  obs <- match.arg(toupper(obs), c("C", "R"))
  n_threads <- check_n_threads(n_threads)
  data <- x2m(data, obs)

  nnd_knn_prepared(
    data,
    k = k,
    metric = metric,
    use_alt_metric = use_alt_metric,
    init = normalize_nnd_init(init),
    init_args = list(
      n_trees = n_trees,
      leaf_size = leaf_size,
      max_tree_depth = max_tree_depth,
      margin = margin
    ),
    ret_forest = FALSE,
    obs = obs,
    n_iters = n_iters,
    delta = delta,
    max_candidates = max_candidates,
    low_memory = low_memory,
    weight_by_degree = weight_by_degree,
    n_threads = n_threads,
    verbose = verbose,
    progress = progress
  )
}


# kNN Construction --------------------------------------------------------

#' Find exact nearest neighbors by brute force
#'
#' Compares all pairs of observations in a dataset. This makes the result
#' useful for checking the accuracy of approximate searches, but the number
#' of comparisons grows quadratically with the number of observations.
#'
#' Each observation is eligible to be its own neighbor. With ties, self can
#' appear later in the list or be absent. Use [self_first_knn()] to put self
#' first or [remove_self_knn()] to exclude self by row number.
#'
#' Numeric inputs are converted to single precision. Rounding can change
#' which neighbors are returned when distances are very close.
#' For dense Euclidean data with two or three features, [kdtree_knn()]
#' provides a double-precision alternative.
#'
#' @param data Matrix of `n` items to generate neighbors for, with observations
#'   in the rows and features in the columns. Optionally, input can be passed
#'   with observations in the columns, by setting `obs = "C"`, which should be
#'   more efficient. Possible formats are [base::data.frame()], [base::matrix()]
#'   or [Matrix::sparseMatrix()]. Sparse matrices should be in `dgCMatrix`
#'   format. Dataframes will be converted to `numerical` matrix format
#'   internally, so if your data columns are `logical` and intended to be used
#'   with the specialized binary `metric`s, you should convert it to a logical
#'   matrix first (otherwise you will get the slower dense numerical version).
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param k Number of nearest neighbors to return.
#' @template metric
#' @param use_alt_metric If `TRUE`, use alternative scores such as squared
#'   Euclidean distance internally and return distances in the requested metric.
#'   With `metric = "jaccard"` and a dense logical matrix, construction uses
#'   ordinary packed Jaccard.
#' @param n_threads Number of threads to use.
#' @param verbose If `TRUE`, log information to the console.
#' @param obs set to `"C"` to indicate that the input `data` orientation stores
#'   each observation as a column. The default `"R"` means that observations are
#'   stored in each row. Storing the data by row is usually more convenient, but
#'   internally your data will be converted to column storage. Passing it
#'   already column-oriented will save some memory and (a small amount of) CPU
#'   usage.
#' @return the nearest neighbor graph as a list containing:
#'   * `idx` an n by k integer matrix of 1-based neighbor indices.
#'   * `dist` an n by k matrix containing the nearest neighbor distances.
#' @examples
#' # Find the 4 nearest neighbors using Euclidean distance
#' # If you pass a data frame, non-numeric columns are removed
#' iris_nn <- brute_force_knn(iris, k = 4, metric = "euclidean")
#'
#' # Manhattan (l1) distance
#' iris_nn <- brute_force_knn(iris, k = 4, metric = "manhattan")
#'
#' # Multi-threading: you can choose the number of threads to use: in real
#' # usage, you will want to set n_threads to at least 2
#' iris_nn <- brute_force_knn(iris, k = 4, metric = "manhattan", n_threads = 1)
#'
#' # Use verbose flag to see information about progress
#' iris_nn <- brute_force_knn(iris, k = 4, metric = "euclidean", verbose = TRUE)
#' @export
brute_force_knn <- function(
  data,
  k,
  metric = "euclidean",
  use_alt_metric = TRUE,
  n_threads = 0,
  verbose = FALSE,
  obs = "R"
) {
  obs <- match.arg(toupper(obs), c("C", "R"))
  n_threads <- check_n_threads(n_threads)
  n_obs <- switch(obs, R = nrow, C = ncol, stop("Unknown obs type"))

  data <- x2m(data, obs)
  check_k(k, n_obs(data))

  actual_metric <- get_actual_metric(
    use_alt_metric,
    metric,
    data,
    verbose,
    for_build = TRUE
  )

  tsmessage(
    thread_msg(
      "Calculating brute force k-nearest neighbors with k = ",
      k,
      n_threads = n_threads
    )
  )
  if (obs == "R") {
    data <- Matrix::t(data)
  }
  if (is_sparse(data)) {
    res <-
      rnn_sparse_brute_force(
        ind = data@i,
        ptr = data@p,
        data = data@x,
        ndim = nrow(data),
        nnbrs = k,
        metric = actual_metric,
        n_threads = n_threads,
        verbose = verbose
      )
  } else if (is.logical(data)) {
    res <-
      rnn_logical_brute_force(
        data,
        k,
        actual_metric,
        n_threads = n_threads,
        verbose = verbose
      )
  } else {
    res <-
      rnn_brute_force(
        data,
        k,
        actual_metric,
        n_threads = n_threads,
        verbose = verbose
      )
  }

  res$idx <- res$idx + 1L

  if (metric != actual_metric) {
    res$dist <-
      apply_alt_metric_correction(metric, res$dist)
  }
  tsmessage("Finished")
  res
}

#' Find nearest neighbors by random selection
#'
#' Create a neighbor graph by randomly selecting neighbors. This is not a useful
#' nearest neighbor method on its own, but can be used with other methods which
#' require initialization, such as [nnd_knn()].
#'
#' @param data Matrix of `n` items to generate random neighbors for, with
#'   observations in the rows and features in the columns. Optionally, input can
#'   be passed with observations in the columns, by setting `obs = "C"`, which
#'   should be more efficient. Possible formats are [base::data.frame()],
#'   [base::matrix()] or [Matrix::sparseMatrix()]. Sparse matrices should be in
#'   `dgCMatrix` format. Dataframes will be converted to `numerical` matrix
#'   format internally, so if your data columns are `logical` and intended to be
#'   used with the specialized binary `metric`s, you should convert it to a
#'   logical matrix first (otherwise you will get the slower dense numerical
#'   version).
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param k Number of nearest neighbors to return.
#' @template metric
#' @param use_alt_metric If `TRUE`, use alternative scores such as squared
#'   Euclidean distance internally and return distances in the requested metric.
#'   With `metric = "jaccard"` and a dense logical matrix, construction uses
#'   ordinary packed Jaccard.
#' @param order_by_distance If `TRUE` (the default), then results for each
#'   item are returned by increasing distance. If you don't need the results
#'   sorted, e.g. you are going to pass the results as initialization to another
#'   routine like [nnd_knn()], set this to `FALSE` to save a small amount of
#'   computational time.
#' @param n_threads Number of threads to use.
#' @param verbose If `TRUE`, log information to the console.
#' @param obs set to `"C"` to indicate that the input `data` orientation stores
#'   each observation as a column. The default `"R"` means that observations are
#'   stored in each row. Storing the data by row is usually more convenient, but
#'   internally your data will be converted to column storage. Passing it
#'   already column-oriented will save some memory and (a small amount of) CPU
#'   usage.
#' @return a random neighbor graph as a list containing:
#'   * `idx` an n by k integer matrix of 1-based neighbor indices.
#'   * `dist` an n by k matrix containing the nearest neighbor distances.
#' @examples
#' # Find 4 random neighbors and calculate their Euclidean distance
#' # If you pass a data frame, non-numeric columns are removed
#' iris_nn <- random_knn(iris, k = 4, metric = "euclidean")
#'
#' # Manhattan (l1) distance
#' iris_nn <- random_knn(iris, k = 4, metric = "manhattan")
#'
#' # Multi-threading: you can choose the number of threads to use: in real
#' # usage, you will want to set n_threads to at least 2
#' iris_nn <- random_knn(iris, k = 4, metric = "manhattan", n_threads = 1)
#'
#' # Use verbose flag to see information about progress
#' iris_nn <- random_knn(iris, k = 4, metric = "euclidean", verbose = TRUE)
#'
#' # These results can be improved by nearest neighbors descent. You don't need
#' # to specify k here because this is worked out from the initial input
#' iris_nn <- nnd_knn(
#'   iris, init = iris_nn, metric = "euclidean", verbose = TRUE
#' )
#' @export
random_knn <-
  function(
    data,
    k,
    metric = "euclidean",
    use_alt_metric = TRUE,
    order_by_distance = TRUE,
    n_threads = 0,
    verbose = FALSE,
    obs = "R"
  ) {
    obs <- match.arg(toupper(obs), c("C", "R"))
    n_threads <- check_n_threads(n_threads)
    n_obs <- switch(obs, R = nrow, C = ncol, stop("Unknown obs type"))
    data <- x2m(data, obs)
    check_k(k, n_obs(data))

    actual_metric <- get_actual_metric(
      use_alt_metric,
      metric,
      data,
      verbose,
      for_build = TRUE
    )

    if (obs == "R") {
      data <- Matrix::t(data)
    }
    res <- random_knn_impl(
      reference = data,
      k = k,
      actual_metric = actual_metric,
      order_by_distance = order_by_distance,
      n_threads = n_threads,
      verbose = verbose
    )
    res$idx <- res$idx + 1L

    if (metric != actual_metric) {
      res$dist <-
        apply_alt_metric_correction(metric, res$dist)
    }
    tsmessage("Finished")
    res
  }

#' Find nearest neighbors using nearest neighbor descent
#'
#' Uses the Nearest Neighbor Descent method due to Dong and co-workers (2011)
#' to optimize an approximate nearest neighbor graph.
#'
#' If no initial graph is provided, a random graph is generated, or you may also
#' specify the use of a graph generated from a forest of random projection
#' trees, using the method of Dasgupta and Freund (2008).
#'
#' @param data Matrix of `n` items to generate neighbors for, with observations
#'   in the rows and features in the columns. Optionally, input can be passed
#'   with observations in the columns, by setting `obs = "C"`, which should be
#'   more efficient. Possible formats are [base::data.frame()], [base::matrix()]
#'   or [Matrix::sparseMatrix()]. Sparse matrices should be in `dgCMatrix`
#'   format. Dataframes will be converted to `numerical` matrix format
#'   internally, so if your data columns are `logical` and intended to be used
#'   with the specialized binary `metric`s, you should convert it to a logical
#'   matrix first (otherwise you will get the slower dense numerical version).
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param k Number of nearest neighbors to return. With a supplied graph,
#'   the default is the number of columns in its index matrix.
#' @template metric
#' @param init Use `"rand"` (the default) for random neighbors or `"tree"`
#'   for a random projection forest (Dasgupta and Freund, 2008).
#'   Alternatively, supply a matrix of neighbor indices or a list with
#'   an `idx` matrix and an optional `dist` matrix of the same size.
#'   Supply one row per observation, nearest first. Keep each distance with
#'   its index and use the requested `metric`. Omit `dist` to calculate it.
#'   All indices are checked. Only the first `k` columns supply starting
#'   neighbors, even if later columns contain closer neighbors.
#'   Each pair is considered in both directions, so another row can supply
#'   a neighbor even when `n_iters = 0`. Random neighbors fill any remaining
#'   slots.
#' @param init_args a list containing arguments to pass to the random partition
#'   forest initialization. See [rpf_knn()] for possible arguments. To avoid
#'   inconsistences with the tree calculation and subsequent nearest neighbor
#'   descent optimization, if you attempt to provide a `metric` or
#'   `use_alt_metric` option in this list it will be ignored.
#' @param n_iters Number of iterations of nearest neighbor descent to carry out.
#'   By default, this will be chosen based on the number of observations in
#'   `data`.
#' @param max_candidates Maximum number of candidate neighbors to try for each
#'   item in each iteration. Use relative to `k` to emulate the "rho"
#'   sampling parameter in the nearest neighbor descent paper. By default, this
#'   is set to `k` or `60`, whichever is smaller. When `n_iters` is positive,
#'   `max_candidates` cannot exceed the number of observations. With
#'   `n_iters = 0`, no candidate heaps are allocated.
#' @param delta The minimum relative change in the neighbor graph allowed before
#'   early stopping. Should be a value between 0 and 1. The smaller the value,
#'   the smaller the amount of progress between iterations is allowed. Default
#'   value of `0.001` means that at least 0.1% of the neighbor graph must
#'   be updated at each iteration.
#' @inheritParams rnnd_build
#' @param weight_by_degree If `TRUE`, then candidates for the local join are
#'   weighted according to their in-degree, so that if there are more than
#'   `max_candidates` in a candidate list, candidates with a smaller degree are
#'   favored for retention. This prevents items with large numbers of edges
#'   crowding out other items and for high-dimensional data is likely to provide
#'   a small improvement in accuracy. Because this incurs a small extra cost of
#'   counting the degree of each node, and because it tends to delay early
#'   convergence, by default this is `FALSE`.
#' @param use_alt_metric If `TRUE`, use alternative scores such as squared
#'   Euclidean distance internally and return distances in the requested metric.
#'   With `metric = "jaccard"` and a dense logical matrix, construction uses
#'   ordinary packed Jaccard.
#'   Queries using the resulting Jaccard forest use log scoring by default. Set
#'   `use_alt_metric = FALSE` to use ordinary Jaccard for queries.
#' @param ret_forest If `TRUE` and `init = "tree"` then the RP forest used to
#'   initialize the nearest neighbors will be returned with the nearest neighbor
#'   data. See the `Value` section for details. The returned forest can be used
#'   as part of initializing the search for new data: see [rpf_knn_query()] and
#'   [rpf_filter()] for more details.
#' @param n_threads Number of threads to use.
#' @param verbose If `TRUE`, log information to the console.
#' @param progress Determines the type of progress information logged if
#'   `verbose = TRUE`. Options are:
#'   * `"bar"`: a simple text progress bar.
#'   * `"dist"`: the sum of the distances in the approximate knn graph at the
#'     end of each iteration.
#' @return the approximate nearest neighbor graph as a list containing:
#'   * `idx` an n by k matrix containing the nearest neighbor indices.
#'   * `dist` an n by k matrix containing the nearest neighbor distances.
#'   * `forest` (if `init = "tree"` and `ret_forest = TRUE` only): the RP forest
#'      used to initialize the neighbor data.
#' @examples
#' # Find 4 (approximate) nearest neighbors using Euclidean distance
#' # If you pass a data frame, non-numeric columns are removed
#' iris_nn <- nnd_knn(iris, k = 4, metric = "euclidean")
#'
#' # Manhattan (l1) distance
#' iris_nn <- nnd_knn(iris, k = 4, metric = "manhattan")
#'
#' # Multi-threading: you can choose the number of threads to use: in real
#' # usage, you will want to set n_threads to at least 2
#' iris_nn <- nnd_knn(iris, k = 4, metric = "manhattan", n_threads = 1)
#'
#' # Use verbose flag to see information about progress
#' iris_nn <- nnd_knn(iris, k = 4, metric = "euclidean", verbose = TRUE)
#'
#' # Nearest neighbor descent uses random initialization, but you can pass any
#' # approximation using the init argument (as long as the metrics used to
#' # calculate the initialization are compatible with the metric options used
#' # by nnd_knn).
#' iris_nn <- random_knn(iris, k = 4, metric = "euclidean")
#' iris_nn <- nnd_knn(
#'   iris, init = iris_nn, metric = "euclidean", verbose = TRUE
#' )
#'
#' # Number of iterations controls how much optimization is attempted. A smaller
#' # value will run faster but give poorer results
#' iris_nn <- nnd_knn(iris, k = 4, metric = "euclidean", n_iters = 2)
#'
#' # You can also control the amount of work done within an iteration by
#' # setting max_candidates
#' iris_nn <- nnd_knn(iris, k = 4, metric = "euclidean", max_candidates = 50)
#'
#' # Optimization may also stop early if not much progress is being made. This
#' # convergence criterion can be controlled via delta. A larger value will
#' # stop progress earlier. The verbose flag will provide some information if
#' # convergence is occurring before all iterations are carried out.
#' set.seed(1337)
#' iris_nn <- nnd_knn(
#'   iris, k = 4, metric = "euclidean", n_iters = 5, delta = 0.5
#' )
#'
#' # To ensure that descent only stops if no improvements are made,
#' # set delta = 0
#' set.seed(1337)
#' iris_nn <- nnd_knn(iris, k = 4, metric = "euclidean", n_iters = 5, delta = 0)
#'
#' # Cache comparisons during refinement at the cost of extra memory.
#' set.seed(1337)
#' iris_nn <- nnd_knn(iris, k = 4, metric = "euclidean", low_memory = FALSE)
#'
#' # Using init = "tree" is usually more efficient than random initialization.
#' # arguments to the tree initialization method can be passed via the init_args
#' # list
#' set.seed(1337)
#' iris_nn <- nnd_knn(iris, k = 4, init = "tree", init_args = list(n_trees = 5))
#' @references
#' Dasgupta, S., & Freund, Y. (2008, May).
#' Random projection trees and low dimensional manifolds.
#' In *Proceedings of the fortieth annual ACM symposium on Theory of computing*
#' (pp. 537-546).
#' \doi{10.1145/1374376.1374452}.
#'
#' Dong, W., Moses, C., & Li, K. (2011, March).
#' Efficient k-nearest neighbor graph construction for generic similarity
#' measures.
#' In *Proceedings of the 20th international conference on World Wide Web*
#' (pp. 577-586).
#' ACM.
#' \doi{10.1145/1963405.1963487}.
#' @export
nnd_knn <- function(
  data,
  k = NULL,
  metric = "euclidean",
  init = "rand",
  init_args = NULL,
  n_iters = NULL,
  max_candidates = NULL,
  delta = 0.001,
  low_memory = TRUE,
  weight_by_degree = FALSE,
  use_alt_metric = TRUE,
  n_threads = 0,
  verbose = FALSE,
  progress = "bar",
  obs = "R",
  ret_forest = FALSE
) {
  progress <- match.arg(tolower(progress), c("bar", "dist"))
  obs <- match.arg(toupper(obs), c("C", "R"))
  n_threads <- check_n_threads(n_threads)
  check_delta(delta)
  n_iters <- check_optional_count(n_iters, "n_iters", min = 0L)
  max_candidates <- check_optional_count(
    max_candidates,
    "max_candidates",
    max = .Machine$integer.max
  )

  actual_metric <-
    get_actual_metric(use_alt_metric, metric, data, verbose, for_build = TRUE)

  data <- x2m(data, obs)

  nnd_knn_impl(
    data = data,
    k = k,
    metric = metric,
    actual_metric = actual_metric,
    init = normalize_nnd_init(init),
    init_args = init_args,
    n_iters = n_iters,
    max_candidates = max_candidates,
    delta = delta,
    low_memory = low_memory,
    weight_by_degree = weight_by_degree,
    use_alt_metric = use_alt_metric,
    n_threads = n_threads,
    verbose = verbose,
    progress = progress,
    ret_forest = ret_forest,
    obs = obs
  )
}

# The build adapters prepare data before forcing NND controls.
# Keep their small scalar header separate from direct nnd_knn.
nnd_knn_prepared <- function(
  data,
  metric,
  use_alt_metric,
  n_iters,
  max_candidates,
  delta,
  verbose,
  progress,
  ...
) {
  progress <- match.arg(tolower(progress), c("bar", "dist"))
  check_delta(delta)
  n_iters <- check_optional_count(n_iters, "n_iters", min = 0L)
  max_candidates <- check_optional_count(
    max_candidates,
    "max_candidates",
    max = .Machine$integer.max
  )
  actual_metric <- get_actual_metric(
    use_alt_metric,
    metric,
    data,
    verbose,
    for_build = TRUE
  )
  nnd_knn_impl(
    data = data,
    metric = metric,
    actual_metric = actual_metric,
    use_alt_metric = use_alt_metric,
    n_iters = n_iters,
    max_candidates = max_candidates,
    delta = delta,
    verbose = verbose,
    progress = progress,
    ...
  )
}

# The data have been validated in the orientation given by obs.
nnd_knn_impl <- function(
  data,
  k,
  metric,
  actual_metric,
  init,
  init_args,
  n_iters,
  max_candidates,
  delta,
  low_memory,
  weight_by_degree,
  use_alt_metric,
  n_threads,
  verbose,
  progress,
  ret_forest,
  obs = "C",
  row_graph = NULL
) {
  data <- dense_build_input(data, actual_metric)
  # Index builds have already oriented the reference for both build and search.
  if (is.null(row_graph)) {
    input <- descent_input(data, obs, metric, init, init_args, ret_forest)
    data <- input$matrix
    row_graph <- input$rows
  }
  n_reference <- if (row_graph) nrow(data) else ncol(data)
  if (is.character(init)) {
    if (is.null(k)) {
      stop("Must provide k")
    }
  } else {
    init <- check_init_graph(init, n_reference, n_reference)
    if (is.null(k)) {
      k <- ncol(init$idx)
    }
  }
  check_k(k, n_reference)
  if (is.null(max_candidates)) {
    max_candidates <- min(k, 60)
  }
  if (is.null(n_iters)) {
    n_iters <- max(5, round(log2(n_reference)))
  }
  if (n_iters > 0L && max_candidates > n_reference) {
    stop("max_candidates must not exceed the number of observations")
  }
  nnd_args <- list(
    metric = actual_metric,
    n_iters = n_iters,
    max_candidates = max_candidates,
    delta = delta,
    low_memory = low_memory,
    weight_by_degree = weight_by_degree,
    n_threads = n_threads,
    verbose = verbose,
    progress_type = progress
  )
  if (is.character(init)) {
    tsmessage("Initializing neighbors using '", init, "' method")
    if (init == "tree") {
      if (is.list(init_args)) {
        init_args$metric <- NULL
        init_args$use_alt_metric <- NULL
      }
      tree_args <- lmerge(
        list(
          data,
          k = k,
          metric = metric,
          use_alt_metric = use_alt_metric,
          actual_metric = actual_metric,
          include_self = FALSE,
          ret_forest = ret_forest,
          unzero = FALSE,
          n_threads = n_threads,
          verbose = verbose
        ),
        init_args
      )
      # Other init_args can override k or data for seeding alone.
      # Keep the general matrix importer for independently configured stages.
      share_input <- row_graph
      if (!share_input && is.matrix(data) && only_tree_controls(init_args)) {
        if (is.logical(data)) {
          margin <- if (is.null(tree_args$margin)) "auto" else tree_args$margin
          share_input <- (actual_metric == "alternative-jaccard" ||
            is_binary_metric(actual_metric)) &&
            find_margin_method(margin, metric, data) == "implicit"
        } else {
          share_input <- is.numeric(data) &&
            uses_normalized_build_rows(actual_metric)
        }
      }
      if (share_input) {
        tree_args$row_graph <- row_graph
        tree_args$descent_args <- nnd_args
      }
      init <- do.call(rpf_knn_impl, tree_args)
      if (share_input) {
        return(finish_nnd_graph(init, k, metric, actual_metric, verbose))
      }
    } else {
      init <- random_knn_impl(
        reference = data,
        k = k,
        actual_metric = actual_metric,
        order_by_distance = FALSE,
        n_threads = n_threads,
        verbose = verbose
      )
    }
    # FIXME: can we just turn off unzero in tree and random return?
    init$idx <- init$idx + 1
    if (any(init$idx == 0)) {
      tsmessage(
        "Warning: initialization failed to find ",
        k,
        " neighbors for all points"
      )
    }
    init <- check_init_graph(init, n_reference, n_reference)
  } else {
    tsmessage("Initializing from user-supplied graph")
    # user-supplied input may need to be transformed to the actual metric
    if (metric != actual_metric && !is.null(init$dist)) {
      tsmessage(
        "Applying metric correction to initial distances from '",
        metric,
        "' to '",
        actual_metric,
        "'"
      )
      init$dist <-
        apply_alt_metric_uncorrection(metric, init$dist)
    }
  }
  forest <- NULL
  if (ret_forest && is.list(init) && !is.null(init$forest)) {
    forest <- init$forest
    init$forest <- NULL
  }

  init <-
    prepare_init_graph(
      init,
      k,
      data = data,
      metric = actual_metric,
      n_threads = n_threads,
      verbose = verbose
    )

  tsmessage(
    thread_msg(
      "Running nearest neighbor descent for ",
      n_iters,
      " iterations",
      n_threads = n_threads
    )
  )

  nnd_args$nn_idx <- init$idx
  nnd_args$nn_dist <- init$dist
  if (is_sparse(data)) {
    nnd_fun <- rnn_sparse_descent
    nnd_args$data <- data@x
    nnd_args$ind <- data@i
    nnd_args$ptr <- data@p
    nnd_args$ndim <- nrow(data)
  } else if (is.logical(data)) {
    nnd_fun <- rnn_logical_descent
    nnd_args$data <- data
  } else {
    nnd_fun <- rnn_descent
    nnd_args$data <- data
  }
  res <- do.call(nnd_fun, nnd_args)

  if (!is.null(forest)) {
    res$forest <- forest
  }
  finish_nnd_graph(res, k, metric, actual_metric, verbose)
}

finish_nnd_graph <- function(res, k, metric, actual_metric, verbose) {
  if (metric != actual_metric) {
    res$dist <-
      apply_alt_metric_correction(metric, res$dist)
  }
  if (any(res$idx == 0)) {
    tsmessage(
      "Warning: NN Descent failed to find ",
      k,
      " neighbors for all points"
    )
  }
  tsmessage("Finished")
  res
}


# kNN Queries -------------------------------------------------------------

#' Query exact nearest neighbors by brute force
#'
#' Compares each query with every reference observation. For large datasets,
#' you can check the accuracy of an approximate search by running this
#' function on a sample of queries against the full reference data.
#'
#' The returned indices refer to reference observations. A query and a
#' reference observation with the same row number are still compared.
#'
#' Numeric inputs are converted to single precision. Rounding can change
#' which neighbors are returned when distances are very close.
#' For dense Euclidean data with two or three features, [kdtree_knn_query()]
#' provides a double-precision alternative.
#'
#' @param query Matrix of `n` query items, with observations in the rows and
#'   features in the columns. Optionally, the data may be passed with the
#'   observations in the columns, by setting `obs = "C"`, which should be more
#'   efficient. The `reference` data must be passed in the same orientation as
#'   `query`. Possible formats are [base::data.frame()], [base::matrix()]
#'   or [Matrix::sparseMatrix()]. Sparse matrices should be in `dgCMatrix`
#'   format. Dataframes will be converted to `numerical` matrix format
#'   internally, so if your data columns are `logical` and intended to be used
#'   with the specialized binary `metric`s, you should convert it to a logical
#'   matrix first (otherwise you will get the slower dense numerical version).
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param reference Matrix of `m` reference items, with observations in the rows
#'   and features in the columns. The nearest neighbors to the queries are
#'   calculated from this data. Optionally, the data may be passed with the
#'   observations in the columns, by setting `obs = "C"`, which should be more
#'   efficient. The `query` data must be passed in the same format and
#'   orientation as `reference`. Possible formats are [base::data.frame()],
#'   [base::matrix()] or [Matrix::sparseMatrix()]. Sparse matrices should be in
#'   `dgCMatrix` format.
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param k Number of nearest neighbors to return.
#' @template metric
#' @param use_alt_metric If `TRUE`, use faster metrics that maintain the
#'   ordering of distances internally (e.g. squared Euclidean distances if using
#'   `metric = "euclidean"`), then apply a correction at the end. Probably
#'   the only reason to set this to `FALSE` is if you suspect that some
#'   sort of numeric issue is occurring with your data in the alternative code
#'   path.
#' @param n_threads Number of threads to use.
#' @param verbose If `TRUE`, log information to the console.
#' @param obs set to `"C"` to indicate that the input `query` and `reference`
#'   orientation stores each observation as a column (the orientation must be
#'   consistent). The default `"R"` means that observations are stored in each
#'   row. Storing the data by row is usually more convenient, but internally
#'   your data will be converted to column storage. Passing it already
#'   column-oriented will save some memory and (a small amount of) CPU usage.
#' @return the nearest neighbor graph as a list containing:
#'   * `idx` an n by k integer matrix of 1-based neighbor indices in
#'   `reference`.
#'   * `dist` an n by k matrix containing the nearest neighbor distances to the
#'   items in `reference`.
#' @examples
#' # 100 reference iris items
#' iris_ref <- iris[iris$Species %in% c("setosa", "versicolor"), ]
#'
#' # 50 query items
#' iris_query <- iris[iris$Species == "versicolor", ]
#'
#' # For each item in iris_query find the 4 nearest neighbors in iris_ref
#' # If you pass a data frame, non-numeric columns are removed
#' # set verbose = TRUE to get details on the progress being made
#' iris_query_nn <- brute_force_knn_query(iris_query,
#'   reference = iris_ref,
#'   k = 4, metric = "euclidean", verbose = TRUE
#' )
#'
#' # Manhattan (l1) distance
#' iris_query_nn <- brute_force_knn_query(iris_query,
#'   reference = iris_ref,
#'   k = 4, metric = "manhattan"
#' )
#' @export
brute_force_knn_query <- function(
  query,
  reference,
  k,
  metric = "euclidean",
  use_alt_metric = TRUE,
  n_threads = 0,
  verbose = FALSE,
  obs = "R"
) {
  obs <- match.arg(toupper(obs), c("C", "R"))
  n_threads <- check_n_threads(n_threads)

  actual_metric <- get_actual_metric(use_alt_metric, metric, reference, verbose)

  check_sparse(reference, query)
  reference <- x2m(reference, obs, "reference")
  query <- x2m(query, obs, "query")
  check_matching_features(reference, query, obs)
  if (obs == "R") {
    reference <- Matrix::t(reference)
    query <- Matrix::t(query)
  }
  check_k(k, ncol(reference), "reference")

  tsmessage(
    thread_msg(
      "Calculating brute force k-nearest neighbors from reference with k = ",
      k,
      n_threads = n_threads
    )
  )

  if (is_sparse(reference)) {
    res <- rnn_sparse_brute_force_query(
      ref_ind = reference@i,
      ref_ptr = reference@p,
      ref_data = reference@x,
      query_ind = query@i,
      query_ptr = query@p,
      query_data = query@x,
      ndim = nrow(query),
      nnbrs = k,
      metric = actual_metric,
      n_threads = n_threads,
      verbose = verbose
    )
  } else if (is.logical(reference)) {
    res <- rnn_logical_brute_force_query(
      reference,
      query,
      k,
      actual_metric,
      n_threads = n_threads,
      verbose = verbose
    )
  } else {
    res <- rnn_brute_force_query(
      reference,
      query,
      k,
      actual_metric,
      n_threads = n_threads,
      verbose = verbose
    )
  }
  res$idx <- res$idx + 1L

  if (use_alt_metric) {
    res$dist <-
      apply_alt_metric_correction(metric, res$dist)
  }
  tsmessage("Finished")

  res
}

#' Query nearest neighbors by random selection
#'
#' Run queries against reference data to return randomly selected neighbors.
#' This is not a useful query method on its own, but can be used with other
#' methods which require initialization.
#'
#' @param query Matrix of `n` query items, with observations in the rows and
#'   features in the columns. Optionally, the data may be passed with the
#'   observations in the columns, by setting `obs = "C"`, which should be more
#'   efficient. The `reference` data must be passed in the same orientation as
#'   `query`. Possible formats are [base::data.frame()], [base::matrix()]
#'   or [Matrix::sparseMatrix()]. Sparse matrices should be in `dgCMatrix`
#'   format. Dataframes will be converted to `numerical` matrix format
#'   internally, so if your data columns are `logical` and intended to be used
#'   with the specialized binary `metric`s, you should convert it to a logical
#'   matrix first (otherwise you will get the slower dense numerical version).
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param reference Matrix of `m` reference items, with observations in the rows
#'   and features in the columns. The nearest neighbors to the queries are
#'   randomly selected from this data. Optionally, the data may be passed with
#'   the observations in the columns, by setting `obs = "C"`, which should be
#'   more efficient. The `query` data must be passed in the same orientation
#'   and format as `reference`. Possible formats are [base::data.frame()],
#'   [base::matrix()] or [Matrix::sparseMatrix()]. Sparse matrices should be in
#'   `dgCMatrix` format.
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param k Number of nearest neighbors to return.
#' @template metric
#' @param use_alt_metric If `TRUE`, use faster metrics that maintain the
#'   ordering of distances internally (e.g. squared Euclidean distances if using
#'   `metric = "euclidean"`), then apply a correction at the end. Probably
#'   the only reason to set this to `FALSE` is if you suspect that some
#'   sort of numeric issue is occurring with your data in the alternative code
#'   path.
#' @param order_by_distance If `TRUE` (the default), then results for each
#'   item are returned by increasing distance. If you don't need the results
#'   sorted, e.g. you are going to pass the results as initialization to another
#'   routine like [graph_knn_query()], set this to `FALSE` to save a
#'   small amount of computational time.
#' @param n_threads Number of threads to use.
#' @param verbose If `TRUE`, log information to the console.
#' @param obs set to `"C"` to indicate that the input `query` and `reference`
#'   orientation stores each observation as a column (the orientation must be
#'   consistent). The default `"R"` means that observations are stored in each
#'   row. Storing the data by row is usually more convenient, but internally
#'   your data will be converted to column storage. Passing it already
#'   column-oriented will save some memory and (a small amount of) CPU usage.
#' @return an approximate nearest neighbor graph as a list containing:
#'   * `idx` an n by k integer matrix of 1-based neighbor indices in
#'     `reference`.
#'   * `dist` an n by k matrix containing the nearest neighbor distances.
#' @examples
#' # 100 reference iris items
#' iris_ref <- iris[iris$Species %in% c("setosa", "versicolor"), ]
#'
#' # 50 query items
#' iris_query <- iris[iris$Species == "versicolor", ]
#'
#' # For each item in iris_query find 4 random neighbors in iris_ref
#' # If you pass a data frame, non-numeric columns are removed
#' # set verbose = TRUE to get details on the progress being made
#' iris_query_random_nbrs <- random_knn_query(iris_query,
#'   reference = iris_ref,
#'   k = 4, metric = "euclidean", verbose = TRUE
#' )
#'
#' # Manhattan (l1) distance
#' iris_query_random_nbrs <- random_knn_query(iris_query,
#'   reference = iris_ref,
#'   k = 4, metric = "manhattan"
#' )
#' @export
random_knn_query <-
  function(
    query,
    reference,
    k,
    metric = "euclidean",
    use_alt_metric = TRUE,
    order_by_distance = TRUE,
    n_threads = 0,
    verbose = FALSE,
    obs = "R"
  ) {
    obs <- match.arg(toupper(obs), c("C", "R"))
    n_threads <- check_n_threads(n_threads)
    n_obs <- switch(obs, R = nrow, C = ncol, stop("Unknown obs type"))

    check_sparse(reference, query)

    reference <- x2m(reference, obs, "reference")
    query <- x2m(query, obs, "query")
    check_matching_features(reference, query, obs)
    check_k(k, n_obs(reference), "reference")

    actual_metric <-
      get_actual_metric(use_alt_metric, metric, reference, verbose)

    if (obs == "R") {
      reference <- Matrix::t(reference)
      query <- Matrix::t(query)
    }

    res <- random_knn_impl(
      reference = reference,
      query = query,
      k = k,
      actual_metric = actual_metric,
      order_by_distance = order_by_distance,
      n_threads = n_threads,
      verbose = verbose
    )
    res$idx <- res$idx + 1L

    if (use_alt_metric) {
      res$dist <-
        apply_alt_metric_correction(metric, res$dist)
    }

    tsmessage("Finished")
    res
  }

#' Query a search graph for nearest neighbors
#'
#' Run queries against a search graph, to return nearest neighbors taken from
#' the reference data used to build that graph.
#'
#' A greedy beam search is used to query the graph, combining two search pruning
#' strategies. The first, due to Iwasaki and Miyazaki (2018), only considers
#' new candidates within a relative distance of the current furthest neighbor
#' in the query's graph. The second, due to Harwood and Drummond (2016), puts a
#' limit on the absolute number of distance calculations to carry out. See the
#' `epsilon` and `max_search_fraction` parameters respectively.
#'
#' @param query Matrix of `n` query items, with observations in the rows and
#'   features in the columns. Optionally, the data may be passed with the
#'   observations in the columns, by setting `obs = "C"`, which should be more
#'   efficient. The `reference` data must be passed in the same orientation as
#'   `query`. Possible formats are [base::data.frame()], [base::matrix()]
#'   or [Matrix::sparseMatrix()]. Sparse matrices should be in `dgCMatrix`
#'   format. Dataframes will be converted to `numerical` matrix format
#'   internally, so if your data columns are `logical` and intended to be used
#'   with the specialized binary `metric`s, you should convert it to a logical
#'   matrix first (otherwise you will get the slower dense numerical version).
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param reference Matrix of `m` reference items, with observations in the rows
#'   and features in the columns. The nearest neighbors to the queries are
#'   calculated from this data. Optionally, the data may be passed with the
#'   observations in the columns, by setting `obs = "C"`, which should be more
#'   efficient. The `query` data must be passed in the same format and
#'   orientation as `reference`. Possible formats are [base::data.frame()],
#'   [base::matrix()] or [Matrix::sparseMatrix()]. Sparse matrices should be in
#'   `dgCMatrix` format.
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param reference_graph Search graph of the `reference` data. Pass the
#'   result of [prepare_search_graph()] directly. You can also use a neighbor
#'   list from [nnd_knn()] or a square `dgCMatrix` with the outgoing neighbors
#'   of observation `i` in column `i`. To convert a list to this format, use
#'   `knn_to_sparse(graph, transpose = TRUE)`.
#' @param k Number of nearest neighbors to return. With an initial matrix or
#'   graph, the default is its width. With `init = NULL` and a graph list in
#'   `reference_graph`, the default is the width of that graph. Otherwise
#'   supply `k` explicitly.
#' @template metric
#' @param use_alt_metric If `TRUE`, use faster metrics that maintain the
#'   ordering of distances internally (e.g. squared Euclidean distances if using
#'   `metric = "euclidean"`), then apply a correction at the end. Probably the
#'   only reason to set this to `FALSE` is if you suspect that some sort of
#'   numeric issue is occurring with your data in the alternative code path. If
#'   a search forest is used for initialization via the `init` parameter, then
#'   the metric is fetched from there and this setting is ignored.
#' @param init Starting neighbors for each query. Use `NULL` for random
#'   neighbors or supply a random projection forest from [rpf_build()] or
#'   [rpf_knn()] with `ret_forest = TRUE`. A forest supplies both `metric`
#'   and `use_alt_metric` for the whole search. The corresponding arguments
#'   to `graph_knn_query()` are ignored.
#'   To choose the starting points, supply a matrix of reference indices or
#'   a list with an `idx` matrix and an optional `dist` matrix of the same size.
#'   Supply one row per query, nearest first. Keep each distance with its
#'   index and use the requested `metric`. Omit `dist` to calculate it.
#'   All indices are checked. The search takes the first `k` columns without
#'   sorting, even when you supply distances. At a tie, put the neighbors
#'   you prefer first. Random neighbors fill empty slots before the search
#'   budget applies.
#' @param epsilon Controls how far to explore beyond the current neighbors
#'   during graph search (Iwasaki and Miyazaki, 2018). The search multiplies
#'   the distance to the farthest current neighbor by `1 + epsilon` on the
#'   internal distance scale. Default Euclidean search uses squared distances,
#'   so `epsilon = 0.1` (the default) allows an ordinary Euclidean distance
#'   about 4.88% larger (`sqrt(1.1) - 1`). With `use_alt_metric = FALSE` for
#'   the search or when building the index, the same value allows 10% more
#'   Euclidean distance. Larger values can improve accuracy at the cost of
#'   more distance calculations. Set `epsilon = 0` for greedy search. The
#'   search can explore the farthest current neighbor if its distance is
#'   positive, but a new candidate must be strictly closer to replace it.
#'   Use `verbose = TRUE` to see the counts and `max_search_fraction` to
#'   limit the work.
#' @param max_search_fraction Maximum fraction of reference observations to
#'   score per query during graph traversal. The default is 1. At 0, the
#'   search returns the starting neighbors. Finding those starting neighbors
#'   and filling any empty slots takes place before this budget applies.
#' @param n_threads Number of threads to use.
#' @param verbose If `TRUE`, log information to the console.
#' @param obs Set to `"R"` (the default) for observations in rows or
#'   `"C"` for observations in columns. Use the same orientation for
#'   `query` and `reference`. A supplied neighbor matrix still has one
#'   row per query.
#' @param return_distances If `FALSE`, return only the neighbor indices.
#'   The search still uses distances to rank neighbors but skips creating
#'   the final distance matrix.
#' @return By default, a list of two matrices with one row per query and
#'   `k` columns. `idx` contains the 1-based indices of the nearest reference
#'   observations and `dist` contains their distances in the requested metric.
#'   With `return_distances = FALSE`, the result is the integer matrix
#'   `idx` alone.
#' @examples
#' # 100 reference iris items
#' iris_ref <- iris[iris$Species %in% c("setosa", "versicolor"), ]
#'
#' # 50 query items
#' iris_query <- iris[iris$Species == "versicolor", ]
#'
#' # First, find the approximate 4-nearest neighbor graph for the references:
#' iris_ref_graph <- nnd_knn(iris_ref, k = 4)
#'
#' # For each item in iris_query find the 4 nearest neighbors in iris_ref.
#' # You need to pass both the reference data and the reference graph.
#' # If you pass a data frame, non-numeric columns are removed.
#' # set verbose = TRUE to get details on the progress being made
#' iris_query_nn <- graph_knn_query(iris_query, iris_ref, iris_ref_graph,
#'   k = 4, metric = "euclidean", verbose = TRUE
#' )
#'
#' # A more complete example, converting the initial knn into a search graph
#' # and using a filtered random projection forest to initialize the search
#' # create initial knn and forest
#' iris_ref_graph <- nnd_knn(iris_ref, k = 4, init = "tree", ret_forest = TRUE)
#' # keep the best tree in the forest
#' forest <- rpf_filter(iris_ref_graph, n_trees = 1)
#' # expand the knn into a search graph
#' iris_ref_search_graph <- prepare_search_graph(iris_ref, iris_ref_graph)
#' # run the query with the improved graph and initialization
#' iris_query_nn <- graph_knn_query(iris_query, iris_ref, iris_ref_search_graph,
#'   init = forest, k = 4
#' )
#'
#' @references
#' Harwood, B., & Drummond, T. (2016).
#' Fanng: Fast approximate nearest neighbour graphs.
#' In *Proceedings of the IEEE Conference on Computer Vision and Pattern
#' Recognition*
#' (pp. 5713-5722).
#'
#' Iwasaki, M., & Miyazaki, D. (2018).
#' Optimization of indexing based on k-nearest neighbor graph for proximity
#' search in high-dimensional data.
#' *arXiv preprint arXiv:1810.07355*.
#' @export
graph_knn_query <- function(
  query,
  reference,
  reference_graph,
  k = NULL,
  metric = "euclidean",
  init = NULL,
  epsilon = 0.1,
  max_search_fraction = 1.0,
  use_alt_metric = TRUE,
  n_threads = 0,
  verbose = FALSE,
  obs = "R",
  return_distances = TRUE
) {
  obs <- match.arg(toupper(obs), c("C", "R"))
  n_threads <- check_n_threads(n_threads)
  check_query_search_controls(epsilon, max_search_fraction, return_distances)
  check_sparse(reference, query)
  reference <- x2m(reference, obs, "reference")
  query <- x2m(query, obs, "query")
  check_matching_features(reference, query, obs)
  if (obs == "R") {
    reference <- Matrix::t(reference)
    query <- Matrix::t(query)
  }

  graph_knn_query_impl(
    query = query,
    reference = reference,
    reference_graph = reference_graph,
    k = k,
    metric = metric,
    init = init,
    epsilon = epsilon,
    max_search_fraction = max_search_fraction,
    use_alt_metric = use_alt_metric,
    n_threads = n_threads,
    verbose = verbose,
    return_distances = return_distances
  )
}

# Both inputs are prepared column-oriented matrices with matching features.
# Public adapters own representation and search-control validation.
graph_knn_query_impl <- function(
  query,
  reference,
  reference_graph,
  k,
  metric,
  init,
  epsilon,
  max_search_fraction,
  use_alt_metric,
  n_threads,
  verbose,
  return_distances,
  check_reference_during_copy = FALSE,
  prepared_query = NULL
) {
  if (is.list(init) && is_rpforest(init)) {
    tsmessage("Reading metric data from forest")
    actual_metric <- forest_scoring_metric(init)
    metric <- init$original_metric
    use_alt_metric <- init$use_alt_metric
    if (use_alt_metric && metric != actual_metric) {
      tsmessage("Using alt metric '", actual_metric, "' for '", metric, "'")
    } else {
      tsmessage("Using metric '", metric, "'")
    }
  } else {
    actual_metric <-
      get_actual_metric(use_alt_metric, metric, reference, verbose)
  }

  reference_graph <- check_reference_graph_size(
    reference_graph,
    ncol(reference)
  )

  # reference and query must be column-oriented at this point
  if (is.null(init)) {
    if (is.null(k)) {
      if (is.list(reference_graph)) {
        k <- get_reference_graph_k(reference_graph)
        tsmessage("Using k = ", k, " from graph")
      } else {
        stop(
          "'k' is required for a sparse 'reference_graph' when 'init' is NULL"
        )
      }
    }
    check_k(k, ncol(reference), "reference")
    tsmessage("Initializing from random neighbors")
    init <- random_knn_impl(
      query = query,
      reference = reference,
      k = k,
      actual_metric = actual_metric,
      order_by_distance = FALSE,
      n_threads = n_threads,
      verbose = verbose
    )
    # FIXME: can we just do the unzeroing inside the init?
    init$idx <- init$idx + 1
  } else if (is.list(init) && is_rpforest(init)) {
    # Call the setter directly to avoid copying the local integer matrix.
    if (is.integer(reference)) {
      reference <- `storage.mode<-`(reference, "double")
    }
    if (is.integer(query)) {
      query <- `storage.mode<-`(query, "double")
    }
    check_k(k, ncol(reference), "reference")
    check_rpforest_matches_reference(
      init,
      ncol(reference),
      nrow(reference),
      is_sparse(reference)
    )
    init <- rpf_knn_query_impl(
      query = query,
      reference = reference,
      forest = init,
      k = k,
      cache = TRUE,
      n_threads = n_threads,
      verbose = verbose,
      check_reference_during_copy = check_reference_during_copy,
      prepared_query = prepared_query
    )
    # Forest seeding has already checked the first reference copy.
    check_reference_during_copy <- FALSE
    if (use_alt_metric) {
      init$dist <-
        apply_alt_metric_uncorrection(metric, init$dist)
    }
  } else if ((is.list(init) && !is.null(init$idx)) || is.matrix(init)) {
    tsmessage("Initializing from user-supplied graph")
    if (is.matrix(init)) {
      init <- list(idx = init)
    }

    # user-supplied distances may need to be transformed to the actual metric
    if (use_alt_metric && !is.null(init$dist)) {
      init$dist <-
        apply_alt_metric_uncorrection(metric, init$dist)
    }

    if (is.null(k)) {
      k <- ncol(init$idx)
      tsmessage("Using k = ", k, " from initial graph")
    }
    check_k(k, ncol(reference), "reference")
  } else {
    stop(
      "'init' must be NULL, a random projection forest, a neighbor-index matrix, or a graph list containing 'idx'"
    )
  }

  init <-
    prepare_init_graph(
      nn = check_init_graph(init, ncol(query), ncol(reference)),
      k = k,
      query = query,
      data = reference,
      metric = actual_metric,
      n_threads = n_threads,
      verbose = verbose
    )

  if (is.list(reference_graph) && any(reference_graph$idx == 0)) {
    tsmessage("Warning: reference knn graph contains missing data")
  }

  stopifnot(
    !is.null(query),
    (methods::is(query, "matrix") ||
      methods::is(query, "sparseMatrix"))
  )
  stopifnot(
    !is.null(init$idx),
    methods::is(init$idx, "matrix"),
    ncol(init$idx) == k,
    nrow(init$idx) == ncol(query)
  )
  stopifnot(
    !is.null(init$dist),
    methods::is(init$dist, "matrix"),
    ncol(init$dist) == k,
    nrow(init$dist) == ncol(query)
  )
  if (is.list(reference_graph)) {
    reference_graph_list <- graph_to_list(reference_graph)
  } else {
    reference_graph_list <- tcsparse_to_list(reference_graph)
  }

  tsmessage(
    thread_msg(
      "Searching nearest neighbor graph with epsilon = ",
      epsilon,
      " and max_search_fraction = ",
      max_search_fraction,
      n_threads = n_threads
    )
  )

  args <- list(
    reference_graph_list = reference_graph_list,
    nn_idx = init$idx,
    nn_dist = init$dist,
    metric = actual_metric,
    epsilon = epsilon,
    max_search_fraction = max_search_fraction,
    n_threads = n_threads,
    verbose = verbose,
    return_distances = return_distances
  )
  if (is_sparse(reference)) {
    res <- do.call(
      rnn_sparse_query,
      c(
        list(
          ref_ind = reference@i,
          ref_ptr = reference@p,
          ref_data = reference@x,
          query_ind = query@i,
          query_ptr = query@p,
          query_data = query@x,
          ndim = nrow(reference),
          prepared_query = prepared_query
        ),
        args
      )
    )
  } else if (is.logical(reference)) {
    res <- do.call(
      rnn_logical_query,
      c(
        list(
          reference = reference,
          query = query,
          prepared_query = prepared_query
        ),
        args
      )
    )
  } else {
    res <- do.call(
      rnn_query,
      c(
        list(
          reference = reference,
          query = query,
          check_reference_during_copy = check_reference_during_copy,
          prepared_query = prepared_query
        ),
        args
      )
    )
  }
  if (return_distances && use_alt_metric) {
    res$dist <-
      apply_alt_metric_correction(metric, res$dist)
  }
  tsmessage("Finished")
  res
}

# Search Graph Preparation ------------------------------------------------

#' Convert a nearest neighbor graph into a search graph
#'
#' Create a graph using existing nearest neighbor data to balance search
#' speed and accuracy using the occlusion pruning and truncation strategies
#' of Harwood and Drummond (2016). The resulting search graph should be more
#' efficient for querying new data than the original nearest neighbor graph.
#'
#' A graph search follows outgoing edges from its starting points. If no
#' other observation lists a point, a search can only find it by starting
#' there. Adding the reverse of each edge lets the search follow a connection
#' in either direction. This can give a popular point many more neighbors
#' to visit, often with considerable overlap among their neighborhoods.
#'
#' Reversing edges cannot connect separate components of the undirected
#' graph. To inspect those components, use [knn_components()] on the original
#' neighbor lists. To keep only pairs that already list each other, use
#' [mutual_mask()].
#'
#' To balance accuracy and search time, `prepare_search_graph()` can prune
#' redundant edges and limit the number of outgoing edges per point.
#' The resulting search graph can be asymmetric or disconnected.
#'
#' 1. Optionally remove occluded forward neighbors.
#' 1. Reverse the remaining edges.
#' 1. Optionally limit the reverse degree and prune occluded reverse neighbors.
#' 1. Merge the forward and reverse graphs.
#' 1. Apply the final degree limit, if enabled.
#'
#' Explicit zero distances in the `graph` will be converted to a small positive
#' number to avoid being dropped in the sparse representation. The one exception
#' is the "self" distance, i.e. any edge in the `graph` which links a node to
#' itself (the diagonal of the sparse distance matrix). These trivial edges
#' aren't useful for search purposes and are always dropped.
#'
#' @param data Matrix of `n` items, with observations in the rows and features
#'   in the columns. Optionally, input can be passed with observations in the
#'   columns, by setting `obs = "C"`, which should be more efficient. Possible
#'   formats are [base::data.frame()], [base::matrix()] or
#'   [Matrix::sparseMatrix()]. Sparse matrices should be in `dgCMatrix` format.
#'   Dataframes will be converted to `numerical` matrix format internally, so if
#'   your data columns are `logical` and intended to be used with the
#'   specialized binary `metric`s, you should convert it to a logical matrix
#'   first (otherwise you will get the slower dense numerical version).
#'   Numeric feature values must be finite: `NA`, `NaN`, `Inf` and `-Inf`
#'   are not allowed.
#' @param graph Neighbor graph for `data`, either a list with `n` by `k`
#'   matrices `idx` and `dist` or a square `dgCMatrix` of distances. The
#'   outgoing neighbors of observation `i` belong in row `i` of the list
#'   matrices or column `i` of the sparse matrix. To convert a list, use
#'   [knn_to_sparse()] with `transpose = TRUE`.
#' @template metric
#' @param use_alt_metric If `TRUE`, use alternative scores such as squared
#'   Euclidean distance internally and return distances in the requested metric.
#'   With `metric = "jaccard"` and a dense logical matrix, construction uses
#'   ordinary packed Jaccard.
#' @param diversify_prob Probability of removing an occluded neighbor.
#'   For example, when searching from `i`, a closer neighbor `p` can provide
#'   a route to a more distant neighbor `q` if `q` is closer to `p` than to
#'   `i`. The direct edge to `q` is then a candidate for removal. Pruning
#'   applies separately to forward and reverse neighbors. Set to `1` to
#'   remove all such candidates, or `0` or `NULL` to skip this step.
#' @param pruning_degree_multiplier Positive multiplier controlling the
#'   maximum number of outgoing edges per observation. The limit is
#'   `max(1, round(k * pruning_degree_multiplier))`, where `k` is the input
#'   list width or the mean number of stored entries per sparse matrix column.
#'   The closest neighbors in the merged graph are retained, regardless of
#'   edge direction before merging. Set to `NULL` or `Inf` to skip this limit.
#' @param prune_reverse If `TRUE`, also apply the degree limit before pruning
#'   occluded reverse neighbors. This can reduce the cost for points listed
#'   by many other observations.
#' @param n_threads Number of threads to use.
#' @param verbose If `TRUE`, log information to the console.
#' @param obs set to `"C"` to indicate that the input `data` orientation stores
#'   each observation as a column. The default `"R"` means that observations are
#'   stored in each row. Storing the data by row is usually more convenient, but
#'   internally your data will be converted to column storage. Passing it
#'   already column-oriented will save some memory and (a small amount of) CPU
#'   usage.
#' @return A sparse `dgCMatrix` with the outgoing neighbors of observation
#'   `i` in column `i`. Pass this matrix directly to [graph_knn_query()].
#'   To count incoming edges with [k_occur()], transpose it first.
#' @examples
#' # 100 reference iris items
#' iris_ref <- iris[iris$Species %in% c("setosa", "versicolor"), ]
#'
#' # 50 query items
#' iris_query <- iris[iris$Species == "virginica", ]
#'
#' # First, find the approximate 4-nearest neighbor graph for the references:
#' ref_ann_graph <- nnd_knn(iris_ref, k = 4)
#'
#' # Reverse edges cannot bridge gaps between these components.
#' knn_components(ref_ann_graph)$n_components
#' ref_search_graph <- prepare_search_graph(iris_ref, ref_ann_graph)
#'
#' # Using the search graph rather than the ref_ann_graph directly may give
#' # more accurate or faster results
#' iris_query_nn <- graph_knn_query(
#'   query = iris_query, reference = iris_ref,
#'   reference_graph = ref_search_graph, k = 4, metric = "euclidean",
#'   verbose = TRUE
#' )
#' @references
#' Harwood, B., & Drummond, T. (2016).
#' Fanng: Fast approximate nearest neighbour graphs.
#' In *Proceedings of the IEEE Conference on Computer Vision and Pattern
#' Recognition*
#' (pp. 5713-5722).
#'
#' Jayaram Subramanya, S., Devvrit, F., Simhadri, H. V., Krishnawamy, R., &
#' Kadekodi, R. (2019).
#' Diskann: Fast accurate billion-point nearest neighbor search on a single
#' node.
#' *Advances in Neural Information Processing Systems*, *32*.
#' @seealso [graph_knn_query()]
#' @export
prepare_search_graph <- function(
  data,
  graph,
  metric = "euclidean",
  use_alt_metric = TRUE,
  diversify_prob = 1.0,
  pruning_degree_multiplier = 1.5,
  prune_reverse = FALSE,
  n_threads = 0,
  verbose = FALSE,
  obs = "R"
) {
  obs <- match.arg(toupper(obs), c("C", "R"))
  n_threads <- check_n_threads(n_threads)

  check_search_graph_controls(
    diversify_prob,
    pruning_degree_multiplier,
    prune_reverse
  )

  data <- x2m(data, obs)
  if (obs == "R") {
    data <- Matrix::t(data)
  }

  prepare_search_graph_impl(
    data = data,
    graph = graph,
    metric = metric,
    use_alt_metric = use_alt_metric,
    diversify_prob = diversify_prob,
    pruning_degree_multiplier = pruning_degree_multiplier,
    prune_reverse = prune_reverse,
    n_threads = n_threads,
    verbose = verbose
  )
}

check_search_graph_controls <- function(
  diversify_prob,
  pruning_degree_multiplier,
  prune_reverse
) {
  if (!is.null(diversify_prob)) {
    check_unit_interval(diversify_prob, "diversify_prob")
  }
  if (!is.null(pruning_degree_multiplier)) {
    degree <- pruning_degree_multiplier
    if (
      !is.numeric(degree) ||
        length(degree) != 1L ||
        is.na(degree) ||
        degree <= 0
    ) {
      stop("pruning_degree_multiplier must be a single positive number or NULL")
    }
  }
  if (
    !is.logical(prune_reverse) ||
      length(prune_reverse) != 1L ||
      is.na(prune_reverse)
  ) {
    stop("prune_reverse must be TRUE or FALSE")
  }
  invisible(NULL)
}

# Data are prepared and column-oriented; pruning controls are accepted.
prepare_search_graph_impl <- function(
  data,
  graph,
  metric,
  use_alt_metric,
  diversify_prob,
  pruning_degree_multiplier,
  prune_reverse,
  n_threads,
  verbose
) {
  actual_metric <-
    get_actual_metric(use_alt_metric, metric, data, verbose, for_build = TRUE)

  graph <- check_square_graph(graph, ncol(data))

  if (is_sparse(graph)) {
    sp <- Matrix::t(graph)
    n_nbrs <- mean(diff(sp@p))
  } else {
    n_nbrs <- check_graph(graph)$k
    tsmessage("Converting graph to sparse format")
    sp <- graph_to_csparse(graph)
  }

  if (metric != actual_metric) {
    sp@x <-
      apply_alt_metric_uncorrection(metric, sp@x)
  }

  sp <- preserve_zeros(sp)

  if (!is.null(diversify_prob) && diversify_prob > 0) {
    tsmessage("Diversifying forward graph")
    fdiv <- diversify(
      data,
      sp,
      metric = actual_metric,
      prune_probability = diversify_prob,
      verbose = verbose,
      n_threads = n_threads
    )
  } else {
    fdiv <- sp
    tsmessage(
      "Forward graph has # edges = ",
      Matrix::nnzero(fdiv),
      " (",
      formatC(100 * nn_sparsity_sp(fdiv)),
      "% sparse)"
    )
  }
  rsp <- reverse_knn_sp(fdiv)
  if (
    prune_reverse &&
      !is.null(pruning_degree_multiplier) &&
      !is.infinite(pruning_degree_multiplier)
  ) {
    max_degree <- max(round(n_nbrs * pruning_degree_multiplier), 1)
    tsmessage("Degree pruning reverse graph to max degree: ", max_degree)
    rsp <-
      degree_prune(
        rsp,
        max_degree = max_degree,
        verbose = verbose,
        n_threads = n_threads
      )
  }

  if (!is.null(diversify_prob) && diversify_prob > 0) {
    tsmessage("Diversifying reverse graph")
    rdiv <- diversify(
      data,
      rsp,
      metric = actual_metric,
      prune_probability = diversify_prob,
      verbose = verbose,
      n_threads = n_threads,
      reverse = TRUE
    )
  } else {
    rdiv <- rsp
    tsmessage(
      "Reverse graph has # edges = ",
      Matrix::nnzero(rdiv),
      " (",
      formatC(100 * nn_sparsity_sp(rdiv)),
      "% sparse)"
    )
  }
  tsmessage("Merging diversified forward and reverse graph")
  merged <- merge_graphs_sp(fdiv, rdiv)

  if (
    !is.null(pruning_degree_multiplier) &&
      !is.infinite(pruning_degree_multiplier)
  ) {
    max_degree <- max(round(n_nbrs * pruning_degree_multiplier), 1)
    tsmessage("Degree pruning merged graph to max degree: ", max_degree)
    res <-
      degree_prune(
        merged,
        max_degree = max_degree,
        verbose = verbose,
        n_threads = n_threads
      )
  } else {
    res <- merged
    tsmessage(
      "Merged graph has # edges = ",
      Matrix::nnzero(res),
      " (",
      formatC(100 * nn_sparsity_sp(res)),
      "% sparse)"
    )
  }

  if (metric != actual_metric) {
    res@x <-
      apply_alt_metric_correction(metric, res@x)
  }

  tsmessage("Finished preparing search graph")
  # return this pre-transposed so we don't have to do it in graph_knn_query
  Matrix::t(res)
}

# Harwood, B., & Drummond, T. (2016).
# Fanng: Fast approximate nearest neighbour graphs.
# In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*
# (pp. 5713-5722).
# "Occlusion pruning"
#
# prune_probability behaves a bit like (but in the opposite direction of) alpha
# Jayaram Subramanya, S., Devvrit, F., Simhadri, H. V., Krishnawamy, R., & Kadekodi, R. (2019).
# Diskann: Fast accurate billion-point nearest neighbor search on a single node.
# Advances in Neural Information Processing Systems, 32.
# the pynndescent implementation at cmuparlay/pbbsbench uses alpha instead of
# a prune_probability (see also https://arxiv.org/abs/2305.04359)
diversify <- function(
  data,
  graph,
  metric = "euclidean",
  prune_probability = 1.0,
  n_threads = 0,
  verbose = FALSE,
  reverse = FALSE
) {
  nnz_before <- Matrix::nnzero(graph)
  sp_before <- nn_sparsity_sp(graph)
  stopifnot(methods::is(graph, "sparseMatrix"))
  gl <- csparse_to_list(graph)

  tsmessage("Occlusion pruning with probability: ", prune_probability)
  args <- list(
    graph_list = gl,
    metric = metric,
    prune_probability = prune_probability,
    n_threads = n_threads,
    verbose = verbose
  )
  if (is_sparse(data)) {
    gl_div <- do.call(
      rnn_sparse_diversify,
      c(
        args,
        list(
          ind = data@i,
          ptr = data@p,
          data = data@x,
          ndim = nrow(data),
          balance_work = reverse
        )
      )
    )
  } else if (is.logical(data)) {
    gl_div <- do.call(
      rnn_logical_diversify,
      c(
        args,
        list(
          data = data
        )
      )
    )
  } else {
    gl_div <- do.call(
      rnn_diversify,
      c(
        args,
        list(
          data = data
        )
      )
    )
  }
  res <- list_to_sparse(gl_div)
  nnz_after <- Matrix::nnzero(res)
  tsmessage(
    "Diversifying reduced # edges from ",
    nnz_before,
    " to ",
    nnz_after,
    " (",
    formatC(100 * sp_before),
    "% to ",
    formatC(100 * nn_sparsity_sp(res)),
    "% sparse)"
  )
  res
}

# FANNG: Fast Approximate Nearest Neighbour Graphs
# "truncating"
# Harwood, B., & Drummond, T. (2016).
# Fanng: Fast approximate nearest neighbour graphs.
# In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*
# (pp. 5713-5722).
degree_prune <-
  function(graph, max_degree = 20, n_threads = 0, verbose = FALSE) {
    stopifnot(methods::is(graph, "sparseMatrix"))
    nnz_before <- Matrix::nnzero(graph)
    sp_before <- nn_sparsity_sp(graph)
    gl <- csparse_to_list(graph)

    gl_div <-
      rnn_degree_prune(gl, max_degree, n_threads = n_threads)
    res <- list_to_sparse(gl_div)
    nnz_after <- Matrix::nnzero(res)
    tsmessage(
      "Degree pruning to max ",
      max_degree,
      " reduced # edges from ",
      nnz_before,
      " to ",
      nnz_after,
      " (",
      formatC(100 * sp_before),
      "% to ",
      formatC(100 * nn_sparsity_sp(res)),
      "% sparse)"
    )
    res
  }


merge_graphs_sp <- function(g1, g2) {
  gl1 <- csparse_to_list(g1)
  gl2 <- csparse_to_list(g2)

  gl_merge <- rnn_merge_graph_lists(gl1, gl2)
  list_to_sparse(gl_merge)
}

nn_sparsity_sp <- function(graph) {
  1 - Matrix::nnzero(graph) / prod(graph@Dim)
}

reverse_knn_sp <- function(graph) {
  stopifnot(methods::is(graph, "sparseMatrix"))
  Matrix::t(Matrix::drop0(graph))
}

# Merge -------------------------------------------------------------------

#' Merge multiple approximate nearest neighbors graphs
#'
#' `merge_knn` takes a list of nearest neighbor graphs and merges them into a
#' single graph, with the same number of neighbors as the first graph. This is
#' useful to combine the results of multiple different nearest neighbor
#' searches: the output will be at least as accurate as the most accurate of the
#' two input graphs, and ideally will be more accurate than either.
#'
#' @param graphs A list of nearest neighbor graphs to merge. Each item in the
#'   list should consist of a sub-list containing:
#'   * `idx` an n by k matrix containing the k nearest neighbor indices.
#'   * `dist` an n by k matrix containing k nearest neighbor distances.
#'   The number of neighbors can differ between graphs, but the merged result
#'   will have the same number of neighbors as the first graph in the list.
#' @param is_query If `TRUE` then the graphs are treated as the result of a knn
#'   query, not a knn building process. Or: is the graph bipartite? This should
#'   be set to `TRUE` if `nn_graphs` are the results of using e.g.
#'   [graph_knn_query()] or [random_knn_query()], and set to `FALSE` if these
#'   are the results of [nnd_knn()] or [random_knn()]. The difference is that if
#'   `is_query = FALSE`, if an index `p` is found in `nn_graph1[i, ]`, i.e. `p`
#'   is a neighbor of `i` with distance `d`, then it is assumed that `i` is a
#'   neighbor of `p` with the same distance. If `is_query = TRUE`, then `i` and
#'   `p` are indexes into two different datasets and the symmetry does not hold.
#'   If you aren't sure what case applies to you, it's safe (but potentially
#'   inefficient) to set `is_query = TRUE`.
#' @param n_threads Number of threads to use.
#' @param verbose If `TRUE`, log information to the console.
#' @return a list containing:
#'   * `idx` an n by k matrix containing the merged nearest neighbor indices.
#'   * `dist` an n by k matrix containing the merged nearest neighbor distances.
#'
#'   The size of `k` in the output graph is the same as that of the first
#'   item in `nn_graphs`.
#' @examples
#' set.seed(1337)
#' # Nearest neighbor descent with 15 neighbors for iris three times,
#' # starting from a different random initialization each time
#' iris_rnn1 <- nnd_knn(iris, k = 15, n_iters = 1)
#' iris_rnn2 <- nnd_knn(iris, k = 15, n_iters = 1)
#' iris_rnn3 <- nnd_knn(iris, k = 15, n_iters = 1)
#'
#' # Merged results should be an improvement over individual results
#' iris_mnn <- merge_knn(list(iris_rnn1, iris_rnn2, iris_rnn3))
#' sum(iris_mnn$dist) < sum(iris_rnn1$dist)
#' sum(iris_mnn$dist) < sum(iris_rnn2$dist)
#' sum(iris_mnn$dist) < sum(iris_rnn3$dist)
#' @export
merge_knn <- function(
  graphs,
  is_query = FALSE,
  n_threads = 0,
  verbose = FALSE
) {
  n_threads <- check_n_threads(n_threads)
  if (length(graphs) == 0) {
    return(list())
  }
  validate_merge_graphs(graphs, is_query = is_query)

  rnn_merge_nn_all(graphs, is_query, n_threads = n_threads, verbose = verbose)
}

# Overlap -----------------------------------------------------------------

#' Overlap between the indices of two nearest neighbor graphs
#'
#' Calculates the mean fraction of neighbors shared by the two graphs.
#' Use this to measure the accuracy of an approximate graph against exact
#' neighbors or to compare two approximate graphs.
#'
#' The graph format is the same as that returned by e.g. [nnd_knn()] and should
#' be of dimensions n by k, where n is the number of points and k is the number
#' of neighbors. If you pass a neighbor graph directly, the index matrix will be
#' extracted if present. If the two graphs have different numbers of neighbors,
#' then the smaller number of neighbors is used by default.
#'
#' For each row, the overlap is the number of distinct neighbors shared in
#' the first `k` columns divided by `k`. Zero marks a missing neighbor and
#' never counts as a match. For example, a row with two distinct neighbors
#' and two zeros has overlap 0.5 with itself at `k = 4`.
#'
#' @param idx1 Indices of a nearest neighbor graph, i.e. a matrix of nearest
#'   neighbor indices. Can also be a list containing an `idx` element.
#' @param idx2 Indices of a nearest neighbor graph, i.e. a matrix of nearest
#'   neighbor indices. Can also be a list containing an `idx` element. This is
#'   considered to be the ground truth.
#' @param k A positive integer no larger than the number of columns in either
#'   index matrix. If `NULL`, use the smaller column count.
#' @param ret_vec If `TRUE`, also return a vector containing the per-item
#'   overlap.
#' @return The mean overlap between `idx1` and `idx2`. If `ret_vec = TRUE`,
#'   return a list with the mean (`mean`) and the per-row values (`overlaps`).
#'   For zero rows, the mean is `NaN` and the vector of overlaps is empty.
#' @examples
#' set.seed(1337)
#' # Generate two random neighbor graphs for iris
#' iris_rnn1 <- random_knn(iris, k = 15)
#' iris_rnn2 <- random_knn(iris, k = 15)
#'
#' # Overlap between the two graphs
#' mean_overlap <- neighbor_overlap(iris_rnn1, iris_rnn2)
#'
#' # Also get a vector of per-item overlap
#' overlap_res <- neighbor_overlap(iris_rnn1, iris_rnn2, ret_vec = TRUE)
#' summary(overlap_res$overlaps)
#' @export
neighbor_overlap <-
  function(idx1, idx2, k = NULL, ret_vec = FALSE) {
    vec <- neighbor_overlapv(idx1, idx2, k)
    mean_overlap <- mean(vec)
    if (ret_vec) {
      res <- list(
        mean = mean_overlap,
        overlaps = vec
      )
    } else {
      res <- mean_overlap
    }
    res
  }

neighbor_overlapv <-
  function(idx, ref_idx, k = NULL) {
    if (is.list(idx)) {
      idx <- idx$idx
    }
    if (is.list(ref_idx)) {
      ref_idx <- ref_idx$idx
    }

    if (is.null(k)) {
      k <- min(ncol(idx), ncol(ref_idx))
    }
    k <- check_count(k, "k", max = ncol(idx))
    if (ncol(ref_idx) < k) {
      stop("Not enough columns in 'idx2' for k = ", k)
    }

    n <- nrow(idx)
    if (nrow(ref_idx) != n) {
      stop("'idx1' and 'idx2' must have the same number of rows")
    }

    nbr_range <- seq_len(k)
    total_intersect <- numeric(n)
    for (i in seq_len(n)) {
      nbrs <- idx[i, nbr_range]
      ref_nbrs <- ref_idx[i, nbr_range]
      total_intersect[i] <-
        length(intersect(nbrs[nbrs != 0L], ref_nbrs[ref_nbrs != 0L]))
    }

    total_intersect / k
  }
