test_that("compact cosine search keeps float starts across query widths", {
  set.seed(510)
  dqrng::dqset.seed(510)
  x <- matrix(rnorm(128 * 17), ncol = 17)
  x[1:2, ] <- 0
  x[3, ] <- x[4, ]
  q <- rbind(x[1:4, ], -x[5:8, ], x[9:14, ] + 0.01)
  model <- rnnd_build(
    x,
    k = 30,
    metric = "cosine",
    n_trees = 3,
    n_search_trees = 2,
    leaf_size = 7
  )
  model$graph <- NULL
  model <- unserialize(serialize(model, NULL))
  ref <- rnnd_prepare(model)
  compact <- rnnd_prepare(model, compact = TRUE)
  ask <- function(index, k, threads = 0, budget = 1, eps = 0.1, dist = TRUE) {
    set.seed(725)
    dqrng::dqset.seed(725)
    z <- rnnd_query(
      index,
      q,
      k = k,
      epsilon = eps,
      max_search_fraction = budget,
      n_threads = threads,
      return_distances = dist
    )
    list(z = z, state = globalenv()$.Random.seed, dq = dq_checkpoint())
  }
  # Check the returned floating point distances independently, including zeros.
  norms <- function(a) sqrt(rowSums(a * a))
  den <- outer(norms(q), norms(x))
  actual <- 1 - tcrossprod(q, x) / den
  actual[den == 0] <- outer(norms(q), norms(x), "!=")[den == 0]
  expect_identical(ask(ref, 15), ask(rnnd_prepare(model, compact = FALSE), 15))
  for (k in c(1L, 15L, 30L, 127L, 128L)) {
    for (workers in c(0L, 2L)) {
      expect_identical(ask(compact, k, workers, 0), ask(ref, k, workers, 0))
      budget <- if (workers == 0L) 0.01 else 1
      eps <- if (workers == 0L) 0.1 else 0.2
      got <- ask(compact, k, workers, budget, eps)
      expect_identical(got[-1], ask(ref, k, workers, budget, eps)[-1])
      z <- got$z
      expect_identical(dim(z$idx), c(nrow(q), k))
      expect_true(all(z$idx %in% seq_len(nrow(x))))
      expect_true(all(apply(z$idx, 1, anyDuplicated) == 0))
      expect_true(all(z$dist[, -1, drop = FALSE] >= z$dist[, -k, drop = FALSE]))
      expected <- actual[cbind(as.vector(row(z$idx)), as.vector(z$idx))]
      expect_lt(max(abs(as.vector(z$dist) - expected)), 5e-6)
      got$z <- z$idx
      expect_identical(ask(compact, k, workers, budget, eps, FALSE), got)
    }
  }
  expect_identical(
    rnnd_query(compact, q[0, ], k = 15, return_distances = FALSE),
    matrix(integer(), 0, 15)
  )
  forest <- model$search_forest
  model$search_forest <- NULL
  override <- rnnd_prepare(model, search_forest = forest, compact = TRUE)
  expect_identical(ask(override, 15), ask(compact, 15))
  expect_error(
    rnnd_query(unserialize(serialize(compact, NULL)), q, k = 15),
    "rnnd_prepare"
  )
})

test_that("compact traversal can cross a worse neighbor within its budget", {
  x <- rbind(c(1, 0.7), c(0, 1), c(1, -0.1), c(-1, -1))
  q <- matrix(c(1, 0.01), nrow = 1)
  model <- rnnd_build(x, k = 2, metric = "cosine", n_trees = 1)
  # Split on the second coordinate. The query starts at 1 and reaching the
  # true nearest neighbor at 3 requires visiting 2 first.
  model$search_forest$trees <- list(list(
    hyperplanes = rbind(c(0, 1), c(0, 0), c(0, 0)),
    offsets = c(0, NaN, NaN),
    children = rbind(c(1L, 2L), c(0L, 2L), c(2L, 4L)),
    indices = 0:3,
    leaf_size = 2
  ))
  model$search_graph <- Matrix::sparseMatrix(i = c(2:4, 1L), j = 1:4, x = 1)
  compact <- rnnd_prepare(model, compact = TRUE)
  nearest <- function(handle, budget = 1) {
    rnnd_query(
      handle,
      q,
      k = 1,
      epsilon = 0.1,
      max_search_fraction = budget
    )$idx[1]
  }
  expect_identical(nearest(rnnd_prepare(model)), 1L)
  expect_identical(nearest(compact, 1 / 4), 1L)
  expect_identical(nearest(compact, 2 / 4), 3L)
})

test_that("cosine reranking recovers neighbors evicted by rounding", {
  # All rows round to (127, 64), slightly closer to q than any original row.
  # The full leaf gives 15 correct starts. Visiting the remaining five evicts
  # three of them from the 17 traversal slots, so reranking needs all 20.
  x <- cbind(1, seq(0.5005, 0.5035, length.out = 20))
  q <- matrix(c(0, 1), nrow = 1)
  model <- rnnd_build(x, k = 15, metric = "cosine", n_trees = 1, leaf_size = 20)
  model$search_graph <- Matrix::sparseMatrix(
    i = 1:19,
    j = rep(20L, 19),
    x = 1,
    dims = c(20L, 20L)
  )
  handle <- rnnd_prepare(model, compact = TRUE)
  got <- rnnd_query(handle, q, k = 15)
  expect_identical(as.vector(got$idx), 20:6)
})

test_that("compact preparation requires a dense numeric cosine index", {
  x <- as.matrix(iris[1:60, 1:4])
  model <- rnnd_build(x, k = 15)
  for (flag in list(NULL, NA, 1, "yes", c(TRUE, FALSE))) {
    expect_error(rnnd_prepare(model, compact = flag), "compact must be")
  }
  expect_error(rnnd_prepare(model, compact = TRUE), "cosine")
  sparse <- rnnd_build(
    Matrix::Matrix(x, sparse = TRUE),
    k = 15,
    metric = "cosine"
  )
  binary <- rnnd_build(x > 3, k = 15, metric = "hamming")
  expect_error(rnnd_prepare(sparse, compact = TRUE), "dense numeric")
  expect_error(rnnd_prepare(binary, compact = TRUE), "dense numeric")
})
