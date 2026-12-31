test_that("epsilon applies to the internal distance in both query APIs", {
  # Point 2 is the only route to point 3. Its distance is 7% larger than
  # the seed's, but its squared distance is more than 10% larger.
  reference <- matrix(c(1, 1.07, 0.1), ncol = 1)
  graph <- Matrix::sparseMatrix(
    i = c(2L, 3L),
    j = c(1L, 2L),
    x = 1,
    dims = c(3L, 3L)
  )
  query <- matrix(0)
  seed <- matrix(1L)
  check_search <- function(alt, epsilon, expected) {
    index <- rnnd_build(reference, k = 2, n_trees = 1, use_alt_metric = alt)
    index$search_graph <- graph
    direct <- graph_knn_query(
      query,
      reference,
      graph,
      k = 1,
      init = seed,
      epsilon = epsilon,
      use_alt_metric = alt
    )
    indexed <- rnnd_query(index, query, k = 1, init = seed, epsilon = epsilon)
    expect_equal(direct$idx[1], expected)
    expect_identical(indexed, direct)
  }
  check_search(FALSE, 0.1, 3L)
  check_search(TRUE, 0.1, 1L)
  check_search(TRUE, 0.21, 3L)
})

test_that("greedy search follows improvements within the traversal budget", {
  # The only route from the starting point to point 3 goes through point 2.
  graph <- Matrix::sparseMatrix(i = 2:3, j = 1:2, x = 1, dims = c(3, 3))
  search <- function(x, alt, budget = 3, verbose = FALSE) {
    graph_knn_query(
      matrix(0),
      matrix(x),
      graph,
      k = 1,
      init = matrix(1L),
      epsilon = 0,
      use_alt_metric = alt,
      max_search_fraction = budget / length(x),
      verbose = verbose
    )
  }

  for (alt in c(FALSE, TRUE)) {
    x <- c(1, 0.5, 0.1)
    for (budget in 0:2) {
      result <- search(x, alt, budget)
      expect_equal(result$idx[1], budget + 1L)
      expect_equal(result$dist[1], x[budget + 1L], tolerance = 1e-6)
    }
    # A newly encountered tie cannot replace point 1 or lead on to point 3.
    expect_equal(search(c(1, -1, 0.1), alt)$idx[1], 1L)
  }

  # An exact match leaves no room for improvement.
  msg <- capture_everything(search(c(0, 1, 2), TRUE, verbose = TRUE))
  expect_match(msg, "max distance calculation = 0 ")
})

test_that("only greedy search expands queued neighbors at the bound", {
  # Each starting point has its own route to a closer neighbor.
  graph <- Matrix::sparseMatrix(i = 3:4, j = 1:2, x = 1, dims = c(4, 4))
  search <- function(x, epsilon) {
    graph_knn_query(
      matrix(0),
      matrix(x),
      graph,
      k = 2,
      init = matrix(1:2, nrow = 1),
      epsilon = epsilon,
      use_alt_metric = FALSE
    )
  }

  # Both tied starting points must be explored, in either order.
  expect_equal(search(c(3, -3, 2, -1), 0)$idx, rbind(4:3))
  # After visiting point 3, the bound is 4 * 1.25 = 5, exactly point 2's
  # distance. With positive epsilon, point 2 must stay unexplored.
  expect_equal(search(c(4, 5, 2, 1), 0.25)$idx, rbind(c(3L, 1L)))
})

test_that("pruning controls are checked before graph construction or random draws", {
  data <- matrix(seq_len(24), ncol = 2)
  graph <- brute_force_knn(data, k = 3)
  set.seed(731)
  dqrng::dqset.seed(731)
  r_state <- .Random.seed
  dq_state <- dq_checkpoint(before_seed = 731L)

  invalid <- list(
    pruning_degree_multiplier = list(0, -Inf, NA_real_, c(1, 2), "1", TRUE),
    diversify_prob = list(-1, 2, NA_real_, c(0, 1), "0.5", FALSE),
    prune_reverse = list(NA, NULL, c(TRUE, FALSE), 1, "TRUE")
  )
  for (name in names(invalid)) {
    for (value in invalid[[name]]) {
      control <- stats::setNames(list(value), name)
      expect_error(
        do.call(prepare_search_graph, c(list(data, graph), control)),
        name
      )
      expect_error(do.call(rnnd_build, c(list(data, k = 3), control)), name)
    }
  }
  expect_identical(.Random.seed, r_state)
  expect_identical(dq_checkpoint(), dq_state)
})

test_that("infinite and NULL degree caps both disable pruning", {
  data <- matrix(seq_len(24), ncol = 2)
  graph <- brute_force_knn(data, k = 3)
  expected <- prepare_search_graph(
    data,
    graph,
    diversify_prob = NULL,
    pruning_degree_multiplier = NULL
  )
  index <- rnnd_build(
    data,
    k = 3,
    init = graph,
    n_iters = 0,
    diversify_prob = 0,
    pruning_degree_multiplier = Inf,
    prune_reverse = TRUE
  )
  expect_equal(index$search_graph, expected)
})
