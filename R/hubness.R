# Hubness -----------------------------------------------------------------

#' Quantify hubness of a nearest neighbor graph
#'
#' `k_occur` returns a vector of the k-occurrences of a nearest neighbor graph
#' as defined by  Radovanovic and co-workers (2010). The k-occurrence of an
#' object is the number of times it occurs among the k-nearest neighbors of
#' objects in a dataset.
#'
#' The k-occurrence can take values between 0 and the size of the dataset. The
#' larger the k-occurrence for an object, the more "popular" it is. Very large
#' values of the k-occurrence (much larger than k) indicates that an object is a
#' "hub" and also implies the existence of "anti-hubs": objects that never
#' appear as k-nearest neighbors of other objects.
#'
#' The presence of hubs can reduce the accuracy of nearest-neighbor descent and
#' other approximate nearest neighbor algorithms in terms of retrieving the
#' exact k-nearest neighbors. However the appearance of hubs can still be
#' detected in these approximate results, so calculating the k-occurrences for
#' the output of nearest neighbor descent is a useful diagnostic step.
#'
#' @param idx A matrix of neighbor indices or a graph containing an `idx`
#'   matrix, as returned by [nnd_knn()]. Indices must be whole numbers in
#'   R's integer range. Labels start at 1. Zero and negative values mark
#'   missing neighbors. Use 0 for a missing neighbor in place of `NA`.
#'   For query results such as those from [graph_knn_query()], labels refer
#'   to the reference data and can exceed the number of rows in `idx`.
#'   For a sparse graph, use one row per observation or query and one
#'   column per reference observation, as returned by [knn_to_sparse()].
#'   Each stored entry counts, including a distance of zero. A search graph
#'   from [prepare_search_graph()] stores outgoing neighbors in columns.
#'   Use `k_occur(Matrix::t(search_graph))` to count incoming edges.
#' @param k The number of closest neighbors to use. Must be between 1 and the
#'   number of columns in `idx`. By default, all columns of `idx` are
#'   used. Ignored if `idx` is sparse.
#' @param include_self If `FALSE`, exclude neighbor `i` from row `i` (the
#'   diagonal of a sparse graph). Other observations at distance zero still
#'   count. Leave this set to `TRUE` when queries and references are different
#'   datasets.
#' @param n_reference Number of reference observations. Supply this to include
#'   zero counts for observations beyond the largest neighbor index. It must be
#'   a nonnegative integer at least as large as every index in `idx`, even in
#'   columns beyond `k`. For a sparse graph it must equal the number of columns.
#' @return An integer vector with one count per reference observation.
#'   By default, its length is the largest positive index in the entire
#'   matrix, or zero if there are no positive indices. For a sparse graph,
#'   the length is always the number of columns.
#' @examples
#' # Only items 1 and 3 appear among the neighbors of these two queries.
#' idx <- rbind(c(1L, 3L), c(3L, 1L))
#' which(k_occur(idx, n_reference = 5) == 0) # items 2, 4 and 5
#'
#' iris_nbrs <- brute_force_knn(iris, k = 15)
#' iris_ko <- k_occur(iris_nbrs$idx)
#' # items 42 and 107 are not in 15 nearest neighbors of any other members of
#' # iris
#' which(iris_ko == 1) # they are only their own nearest neighbor
#' max(iris_ko) # most "popular" item appears on 29 15-nearest neighbor lists
#' which(iris_ko == max(iris_ko)) # it's iris item 64
#' # with k = 15, a maximum k-occurrence = 29 ~= 1.9 * k, which is not a cause
#' # for concern
#' @references
#' Radovanovic, M., Nanopoulos, A., & Ivanovic, M. (2010).
#' Hubs in space: Popular nearest neighbors in high-dimensional data.
#' *Journal of Machine Learning Research*, *11*, 2487-2531.
#' <https://www.jmlr.org/papers/v11/radovanovic10a.html>
#'
#' Bratic, B., Houle, M. E., Kurbalija, V., Oria, V., & Radovanovic, M. (2019).
#' The Influence of Hubness on NN-Descent.
#' *International Journal on Artificial Intelligence Tools*, *28*(06), 1960002.
#' \doi{10.1142/S0218213019600029}
#' @export
k_occur <- function(idx, k = NULL, include_self = TRUE, n_reference = NULL) {
  n_reference <- check_optional_count(
    n_reference,
    "n_reference",
    min = 0L,
    max = .Machine$integer.max
  )
  if (methods::is(idx, "sparseMatrix")) {
    if (!is.null(n_reference) && n_reference != ncol(idx)) {
      stop("n_reference must equal the number of columns in the sparse graph")
    }
    # Count each stored position once, including zero distances.
    graph <- methods::as(idx, "CsparseMatrix")
    pattern <- methods::as(graph, "nMatrix")
    counts <- as.integer(Matrix::colSums(pattern))
    if (!include_self) {
      self <- which(Matrix::diag(pattern))
      counts[self] <- counts[self] - 1L
    }
    return(counts)
  }
  if (is.list(idx)) {
    idx <- idx$idx
  }
  if (!methods::is(idx, "matrix")) {
    stop("Expected a matrix of neighbor indices in 'idx'")
  }
  if (is.null(k)) {
    k <- ncol(idx)
  }
  k <- check_count(k, "k", max = ncol(idx))
  if (!is.numeric(idx)) {
    stop("'idx' must contain numeric neighbor indices")
  }
  if (anyNA(idx)) {
    stop("Neighbor indices must not be NA; use 0 for missing entries")
  }
  check_graph_indices(idx, "Neighbor graph")
  max_idx <- max(0L, idx)
  if (is.null(n_reference)) {
    n_reference <- max_idx
  } else if (n_reference < max_idx) {
    stop(
      "n_reference must be at least the largest neighbor index (",
      max_idx,
      ")"
    )
  }
  rnn_reverse_nbr_size(idx, k, n_reference, include_self)
}
