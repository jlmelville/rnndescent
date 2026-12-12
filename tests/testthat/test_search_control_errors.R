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

test_that("search pruning rejects invalid degree and probability values", {
  data <- matrix(1:6, nrow = 3)
  graph <- brute_force_knn(data, k = 2)
  for (value in list(0, NA_real_, c(1, 0))) {
    expect_error(
      prepare_search_graph(data, graph, pruning_degree_multiplier = value),
      "'pruning_degree_multiplier' must be greater than 0"
    )
  }
  for (value in list(-1, 2, NA_real_, c(0, 2))) {
    expect_error(
      prepare_search_graph(data, graph, diversify_prob = value),
      "'diversify_prob' must be between 0 and 1"
    )
  }
})

test_that("invalid pruning controls leave the build RNG state untouched", {
  data <- matrix(seq_len(24), ncol = 2)
  set.seed(731)
  dqrng::dqset.seed(731)
  r_state <- .Random.seed
  dq_state <- dqrng::dqrng_get_state()

  expect_error(rnnd_build(data, k = 3, diversify_prob = 2), "diversify_prob")
  expect_identical(.Random.seed, r_state)
  expect_identical(dqrng::dqrng_get_state(), dq_state)
  expect_error(
    rnnd_build(data, k = 3, pruning_degree_multiplier = 0),
    "pruning_degree_multiplier"
  )
  expect_identical(.Random.seed, r_state)
  expect_identical(dqrng::dqrng_get_state(), dq_state)
})
