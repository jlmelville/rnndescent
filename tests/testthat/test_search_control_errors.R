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

test_that("pruning controls are checked before graph construction or random draws", {
  data <- matrix(seq_len(24), ncol = 2)
  graph <- brute_force_knn(data, k = 3)
  set.seed(731)
  dqrng::dqset.seed(731)
  r_state <- .Random.seed
  dq_state <- dqrng::dqrng_get_state()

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
  expect_identical(dqrng::dqrng_get_state(), dq_state)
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
