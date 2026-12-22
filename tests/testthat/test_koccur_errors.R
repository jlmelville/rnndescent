test_that("k-occurrence identifies invalid neighbor indices and k", {
  idx <- matrix(c(1L, 2L, 2L, 3L, 3L, 1L), ncol = 2, byrow = TRUE)
  expect_error(
    k_occur(list(idx = 1:3)),
    "Expected a matrix of neighbor indices"
  )
  for (k in list(0, NA_real_, 1.5, 3, c(1L, 2L))) {
    expect_error(
      k_occur(idx, k = k),
      "k must be a single integer between 1 and 2"
    )
  }
})

test_that("k-occurrence validates every label before sizing the result", {
  graph <- brute_force_knn(iris, k = 5)
  graph$idx[1, 1] <- NA
  expect_error(k_occur(graph$idx), "indices must not be NA")
  expect_error(k_occur(matrix(NA_integer_)), "indices must not be NA")
  expect_error(k_occur(matrix("1")), "numeric")

  # Even unused columns determine the length of the count vector.
  limit <- .Machine$integer.max + 1
  for (label in c(1.5, Inf, -Inf, limit, -limit)) {
    idx <- matrix(c(1, label), nrow = 1)
    expect_no_warning(
      expect_error(k_occur(list(idx = idx), k = 1), "finite whole numbers")
    )
  }
})

test_that("k-occurrence keeps reference labels beyond the counted columns", {
  idx <- rbind(c(3, 10), c(-1, 0))
  expect_identical(k_occur(idx, k = 1), tabulate(3L, nbins = 10))
  expect_identical(k_occur(matrix(-1L)), integer())
  expect_identical(k_occur(matrix(integer(), 0, 2)), integer())
})

test_that("the reference size must cover every label, even outside k", {
  idx <- matrix(c(1, 4), nrow = 1)
  expect_error(k_occur(idx, k = 1, n_reference = 3), "n_reference.*4")
  expect_identical(k_occur(idx, k = 1, n_reference = 4), c(1L, 0L, 0L, 0L))

  for (n in list(-1, 1.5, NA, Inf, TRUE, "4", 4:5, .Machine$integer.max + 1)) {
    expect_error(k_occur(idx, n_reference = n), "n_reference must be a single")
  }
})

test_that("a sparse graph defines its reference size by column count", {
  graph <- Matrix::sparseMatrix(i = 1:2, j = c(3L, 1L), x = 1, dims = c(2L, 5L))
  expect_identical(
    k_occur(graph, k = stop("k must not be evaluated"), n_reference = 5),
    c(1L, 0L, 1L, 0L, 0L)
  )
  for (n in c(4, 6)) {
    expect_error(k_occur(graph, n_reference = n), "n_reference.*columns")
  }
})

test_that("native neighbor counts guard both matrix and vector bounds", {
  # The native interface must also guard against an undersized count vector.
  idx <- matrix(c(2L, 1L), ncol = 1)
  expect_error(rnn_reverse_nbr_size(idx, 2, 2), "neighbor columns")
  expect_error(rnn_reverse_nbr_size(idx, 1, NA_real_), "Invalid length")
  expect_error(rnn_reverse_nbr_size(idx, 1, 1), "exceeds the length")
})

test_that("sparse k-occurrence still ignores k before dense validation", {
  graph <- Matrix::sparseMatrix(
    i = c(1L, 2L, 3L),
    j = c(1L, 1L, 2L),
    x = c(1, 1, 1),
    dims = c(4L, 4L)
  )
  expect_identical(
    k_occur(graph, k = stop("k must not be evaluated")),
    c(2L, 1L, 0L, 0L)
  )
  expect_identical(
    k_occur(graph, k = NA_real_, include_self = FALSE),
    c(1L, 1L, 0L, 0L)
  )
})
