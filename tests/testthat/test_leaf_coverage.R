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
