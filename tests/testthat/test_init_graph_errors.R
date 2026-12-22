test_that("descent explains malformed initial graph components", {
  data <- matrix(c(0, 0, 1, 0, 0, 2, 3, 1), ncol = 2, byrow = TRUE)
  cases <- list(
    not_a_list = list(FALSE, "initial neighbor graph must be a list"),
    missing_idx = list(
      list(dist = 1:2),
      "initial neighbor graph must contain an 'idx' component"
    ),
    idx_vector = list(
      list(idx = 1:4),
      "initial neighbor graph 'idx' must be a matrix"
    ),
    dist_vector = list(
      list(idx = matrix(1L, 4, 2), dist = 1:6),
      "initial neighbor graph 'dist' must be a matrix"
    ),
    row_mismatch = list(
      list(idx = matrix(1L, 4, 2), dist = matrix(1, 3, 2)),
      "initial neighbor graph 'idx' and 'dist' must have the same dimensions"
    ),
    column_mismatch = list(
      list(idx = matrix(1L, 4, 2), dist = matrix(1, 4, 1)),
      "initial neighbor graph 'idx' and 'dist' must have the same dimensions"
    )
  )
  for (case in cases) {
    expect_error(
      nnd_knn(data, k = 2, init = case[[1]], n_iters = 0),
      case[[2]],
      fixed = TRUE
    )
  }
})

test_that("graph queries diagnose malformed initial distances", {
  data <- matrix(1:8, ncol = 2)
  graph <- brute_force_knn(data, k = 2)
  query <- data[1:2, , drop = FALSE]
  init <- list(idx = matrix(1L, 2, 2), dist = 1:4)
  expect_error(
    graph_knn_query(query, data, graph, k = 2, init = init),
    "initial neighbor graph 'dist' must be a matrix",
    fixed = TRUE
  )
})

test_that("descent infers k from supplied indices and validates explicit widths", {
  data <- matrix(2^(0:5), ncol = 1)
  graph <- brute_force_knn(data, k = 3)
  for (build in list(nnd_knn, rnnd_knn, rnnd_build)) {
    for (init in list(graph$idx, graph)) {
      for (k in list(0, -1, 1.5, 7, c(2, 3))) {
        expect_error(
          build(data, k = k, init = init, n_iters = 0),
          "k must be a single integer between 1 and 6"
        )
      }
      result <- build(data, k = NULL, init = init, n_iters = 0)
      if (identical(build, rnnd_build)) {
        result <- result$graph
      }
      expect_equal(result$idx, graph$idx)
      expect_equal(result$dist, graph$dist)
    }
  }
})

test_that("descent checks the supplied graph before inferring k", {
  data <- matrix(1:4, ncol = 1)
  expect_error(
    nnd_knn(data, init = FALSE),
    "initial neighbor graph must be a list"
  )
  expect_error(nnd_knn(data, init = list(idx = 1:4)), "'idx' must be a matrix")
  expect_error(nnd_knn(data, init = matrix(1L, 4, 5)), "k must be")
})

test_that("supplied graphs respect explicit and default result widths", {
  data <- matrix(seq_len(32), ncol = 1)
  graph <- brute_force_knn(data, k = 3)
  small <- nnd_knn(data, k = 1, init = graph, n_iters = 0)
  expect_equal(small$idx[, 1], seq_len(32))
  set.seed(121)
  padded <- rnnd_knn(data, init = graph$idx, n_iters = 0)
  expect_equal(ncol(padded$idx), 30)
  expect_true(all(padded$idx > 0))
  index <- rnnd_build(data, init = graph, n_iters = 0)
  expect_equal(ncol(index$graph$idx), 30)
})
