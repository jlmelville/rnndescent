test_that("serial Euclidean refinement preserves neighbors and random draws", {
  set.seed(811)
  x <- matrix(rnorm(257 * 17), nrow = 257)
  x[1:4, ] <- 0
  x[5:8, ] <- x[9:12, ]

  run <- function(data, obs, trees) {
    set.seed(812)
    dqrng::dqset.seed(812)
    graph <- rnnd_knn(
      data,
      k = 15,
      obs = obs,
      n_trees = trees,
      leaf_size = 9
    )
    list(graph, .Random.seed, dqrng::dqrunif(4))
  }

  # The column input uses the ordinary refinement path. Check incomplete
  # initial heaps and tree counts on both sides of a label block boundary.
  for (trees in c(1, 7, 8, 9, 17)) {
    expect_identical(run(x, "R", trees), run(t(x), "C", trees))
  }
})

test_that("parallel refinement keeps self matches after filtering leaf pairs", {
  # One leaf covers every distinct pair. Only self matches need scoring.
  x <- matrix(as.double(seq_len(33)), ncol = 1)
  graph <- rnnd_knn(
    x,
    k = 5,
    n_trees = 1,
    leaf_size = nrow(x),
    max_candidates = nrow(x),
    n_iters = 1,
    n_threads = 2
  )

  expect_equal(graph$idx[, 1], seq_len(nrow(x)))
  expect_equal(graph$dist[, 1], rep(0, nrow(x)))
})
