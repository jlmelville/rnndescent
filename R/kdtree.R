#' Find exact Euclidean neighbors in two or three dimensions
#'
#' Use `kdtree_knn()` to find neighbors within a dataset and
#' `kdtree_knn_query()` to find neighbors of new points in a reference dataset.
#' Each call builds a k-d tree and searches it on one thread.
#'
#' @param data,reference A dense numeric matrix with two or three features,
#'   or a data frame. Only numeric columns of a data frame are used.
#' @param query Points to look up, in the same orientation and feature order
#'   as `reference`. All reference points are eligible, even when a query
#'   matches a reference point exactly.
#' @param k Number of neighbors to return per point, up to the number of
#'   eligible reference points.
#' @param exclude_self If `TRUE`, exclude each observation from its own
#'   neighbors by index. Other observations at the same coordinates remain
#'   eligible. By default, each observation competes with all the others,
#'   so a tie can place it after another point or outside the first `k`.
#' @param obs Whether observations are rows (`"R"`, the default) or
#'   columns (`"C"`).
#'
#' @return A list with two matrices. Each has one row per observation in
#'   `data` or `query` and `k` columns. `idx` contains 1-based integer indices
#'   into `data` or `reference`. `dist` contains Euclidean distances in the
#'   original units, sorted from smallest to largest.
#'
#' @details
#' The search uses double precision for coordinates and distances. It orders
#' neighbors by the distance after taking the square root, breaking ties by
#' the smaller original index. [brute_force_knn()] and [brute_force_knn_query()]
#' use single precision internally, so very close neighbors can differ.
#' For a few queries, a brute force scan can be faster than building a tree.
#'
#' Coordinates must be finite. Zero is allowed. To keep squared differences
#' in range, nonzero absolute values must lie between
#' `sqrt(.Machine$double.xmin) / .Machine$double.eps` and
#' `sqrt(.Machine$double.xmax / 16)`, inclusive. If needed, multiply all
#' coordinates, including queries, by the same positive factor and divide
#' the returned distances by that factor. For data spanning very different
#' scales, there may be no suitable factor.
#'
#' @examples
#' points <- rbind(c(0, 0), c(0, 0), c(3, 4))
#' kdtree_knn(points, k = 1, exclude_self = TRUE)
#' kdtree_knn_query(matrix(c(0, 0), nrow = 1), points, k = 2)
#' @export
kdtree_knn <- function(data, k, exclude_self = FALSE, obs = "R") {
  if (
    !is.logical(exclude_self) ||
      length(exclude_self) != 1L ||
      is.na(exclude_self)
  ) {
    stop("exclude_self must be TRUE or FALSE")
  }
  data <- kdtree_input(data, obs, "data")
  if (exclude_self && nrow(data) < 2L) {
    stop("Excluding self requires at least two observations")
  }
  check_k(k, nrow(data) - exclude_self)
  rnn_kdtree(data, NULL, k, exclude_self)
}

#' @rdname kdtree_knn
#' @export
kdtree_knn_query <- function(query, reference, k, obs = "R") {
  reference <- kdtree_input(reference, obs, "reference")
  check_k(k, nrow(reference), "reference")
  query <- kdtree_input(query, obs, "query")
  check_matching_features(reference, query, "R")
  rnn_kdtree(reference, query, k, FALSE)
}

kdtree_input <- function(x, obs, name) {
  obs <- match.arg(toupper(obs), c("C", "R"))
  if (!(is.matrix(x) || is.data.frame(x)) || isS4(x)) {
    stop(name, " must be a dense numeric matrix or a data frame")
  }
  x <- x2m(x, obs, name)
  if (!is.numeric(x)) {
    stop(name, " must contain numeric coordinates")
  }
  if (obs == "C") {
    x <- t(x)
  }
  if (!ncol(x) %in% 2:3) {
    stop(name, " must have two or three features")
  }
  x
}
