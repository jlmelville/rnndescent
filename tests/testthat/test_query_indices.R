test_that("indices-only queries preserve neighbor order and both RNG streams", {
  set.seed(739L)
  x <- matrix(runif(48 * 11), nrow = 48)
  x[x < 0.6] <- 0
  x[2, ] <- x[1, ]
  for (data in list(x, x > 0, Matrix::Matrix(x, sparse = TRUE))) {
    index <- rnnd_build(
      data,
      k = 8L,
      metric = if (is.logical(data)) "jaccard" else "euclidean",
      n_trees = 2L,
      leaf_size = 4L,
      n_iters = 1L
    )
    query <- data[1:8, , drop = FALSE]
    for (model in list(index, rnnd_prepare(index))) {
      for (threads in c(0L, 2L)) {
        expected <- seeded_query(model, query, n_threads = threads)
        expected$result <- expected$result$idx
        actual <- seeded_query(
          model,
          query,
          n_threads = threads,
          return_distances = FALSE
        )
        expect_identical(actual, expected)
      }
      empty <- query[integer(), , drop = FALSE]
      expect_identical(
        rnnd_query(model, empty, k = 1L, return_distances = FALSE),
        matrix(integer(), 0L, 1L)
      )
    }
  }
})

test_that("indices-only graph search sorts supplied starts at zero budget", {
  reference <- matrix(c(3, 0, 5), nrow = 1L)
  graph <- brute_force_knn(reference, k = 2L, obs = "C")
  search <- function(return_distances) {
    graph_knn_query(
      matrix(c(1, 4.5), nrow = 1L),
      reference,
      graph,
      init = rbind(c(1L, 2L), c(1L, 3L)),
      max_search_fraction = 0,
      obs = "C",
      return_distances = return_distances
    )
  }
  ids <- search(FALSE)
  expect_identical(ids, rbind(c(2L, 1L), c(3L, 1L)))
  expect_identical(ids, search(TRUE)$idx)
})

test_that("return_distances must be a single logical value", {
  x <- matrix(1:8, ncol = 2)
  index <- rnnd_build(x, k = 2)
  for (value in list(NULL, NA, 0, "FALSE", c(TRUE, FALSE))) {
    expect_error(
      rnnd_query(index, x, k = 2, return_distances = value),
      "return_distances must be TRUE or FALSE"
    )
    expect_error(
      graph_knn_query(x, x, index$graph, k = 2, return_distances = value),
      "return_distances must be TRUE or FALSE"
    )
  }
})
