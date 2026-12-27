test_that("k-d trees match an exhaustive double search in both orientations", {
  # Sum one coordinate at a time, then sort all reference rows.
  exhaustive <- function(x, q, k, exclude = FALSE) {
    d <- matrix(0, nrow(q), nrow(x))
    for (j in seq_len(ncol(x))) {
      d <- d + outer(q[, j], x[, j], "-")^2
    }
    if (exclude) {
      diag(d) <- Inf
    }
    d <- sqrt(d)
    idx <- t(apply(d, 1, function(row) order(row, seq_along(row))[seq_len(k)]))
    list(
      idx = idx,
      dist = matrix(d[cbind(as.vector(row(idx)), as.vector(idx))], ncol = k)
    )
  }

  i <- seq_len(81)
  for (p in 2:3) {
    x <- cbind(i / 7, (i %% 13) / 3, sin(i))[, seq_len(p)]
    q <- x[c(7, 3, 7, 61), ] + 0.1
    expect_identical(kdtree_knn(x, 5), exhaustive(x, x, 5))
    expect_identical(
      kdtree_knn(t(x), 5, exclude_self = TRUE, obs = "C"),
      exhaustive(x, x, 5, exclude = TRUE)
    )
    expected <- exhaustive(x, q, 5)
    expect_identical(kdtree_knn_query(q, x, 5), expected)
    expect_identical(kdtree_knn_query(t(q), t(x), 5, obs = "C"), expected)
    expect_identical(
      kdtree_knn(data.frame(x, label = "a"), 5),
      kdtree_knn(x, 5)
    )
  }
})

test_that("exclusion skips only the training row, even among coincident points", {
  x <- rbind(c(0L, 0L), c(0L, 0L), c(3L, 4L))
  expect_identical(kdtree_knn(x, 1)$idx[, 1], c(1L, 1L, 3L))
  others <- kdtree_knn(x, 2, exclude_self = TRUE)
  expect_identical(others$idx[, 1], c(2L, 1L, 1L))
  expect_identical(others$dist[, 1], c(0, 0, 5))
  expect_identical(kdtree_knn_query(x, x, 3), kdtree_knn(x, 3))
  expect_identical(
    kdtree_knn_query(x[0, ], x, 2),
    list(idx = matrix(integer(), 0, 2), dist = matrix(0, 0, 2))
  )
})

test_that("a tied box can win after rounding the square root", {
  # The negative half is visited first. ID 1 is in the positive half,
  # with squared distance 1 + 2^-52 but Euclidean distance rounded to 1.
  x <- cbind(rep(c(1, -1), each = 24), rep(c(2^-26, 0), each = 24))
  g <- kdtree_knn_query(matrix(0, 1, 2), x, 1)
  expect_identical(g$idx[1], 1L)
  expect_identical(g$dist[1], 1)
})

test_that("safe coordinate limits are inclusive on both sides of a query", {
  # Use exact binary64 endpoints. Rounding the upper square root twice
  # can produce 2^510, one representable value outside the range.
  lo <- 2^-459
  hi <- 2^510 * (1 - 2^-53)
  x <- cbind(c(-hi, hi, lo, lo * (1 + .Machine$double.eps)), 0, 0)
  g <- kdtree_knn(x, 4)
  expect_identical(kdtree_knn_query(x, x, 4), g)
  expect_identical(g$dist[1, 4], 2 * hi)
  expect_identical(g$dist[3, 2], 2^-511)
  for (v in c(-lo * (1 - 2^-53), 2^510, 1e-170)) {
    bad <- matrix(c(v, 0, 0), 1)
    expect_error(kdtree_knn(bad, 1), "rescale")
    expect_error(kdtree_knn_query(bad, x, 1), "rescale")
  }
})

test_that("k-d trees reject invalid counts and unsupported inputs", {
  x <- matrix(1:6, 3)
  expect_error(kdtree_knn(x, 3, exclude_self = TRUE), "k must")
  expect_error(kdtree_knn(x, 1, exclude_self = NA), "exclude_self")
  expect_error(kdtree_knn_query(x, x, 1.5), "k must")
  expect_error(kdtree_knn_query(cbind(x, 1), x, 1), "same number")
  expect_error(kdtree_knn(x[0, ], 1), "observation")
  expect_error(kdtree_knn(cbind(x, x), 1), "two or three")
  expect_error(kdtree_knn(Matrix::Matrix(x, sparse = TRUE), 1), "dense")
  expect_error(kdtree_knn(x > 0, 1), "numeric")
  expect_error(kdtree_knn_query(x * Inf, x, 1), "finite")
})
