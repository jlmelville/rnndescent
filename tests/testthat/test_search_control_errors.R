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
