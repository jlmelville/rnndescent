test_that("dense row and column graph builds agree on neighbors and RNG", {
  set.seed(37)
  x <- matrix(rnorm(67 * 35), 67, 35)
  x[1, ] <- 0
  x[2, ] <- x[3, ]
  build <- function(data, metric, obs) {
    set.seed(41)
    g <- rnnd_knn(data, k = 8, metric = metric, obs = obs, n_threads = 1)
    list(graph = g, rng = .Random.seed)
  }
  for (metric in c("cosine", "euclidean", "manhattan", "dot")) {
    expect_identical(build(x, metric, "R"), build(t(x), metric, "C"))
  }
})

test_that("dense row builds retain the same query index as column builds", {
  set.seed(92)
  x <- matrix(rnorm(91 * 35), 91, dimnames = list(NULL, paste0("v", 1:35)))
  build <- function(data, obs, metric, trees) {
    set.seed(53)
    rnnd_build(
      data,
      k = 9,
      metric = metric,
      n_trees = 4,
      n_search_trees = trees,
      n_threads = 1,
      obs = obs
    )
  }
  for (metric in c("cosine", "euclidean", "manhattan")) {
    for (trees in c(1L, 2L)) {
      rows <- build(x, "R", metric, trees)
      cols <- build(t(x), "C", metric, trees)
      expect_identical(rows, cols)
    }
  }
})

test_that("equivalent tree arguments reuse dense rows for graphs and indexes", {
  data <- matrix(as.double(seq_len(128)), ncol = 4)
  original <- rnn_rp_tree_knn_explicit
  fused <- FALSE
  local_mocked_bindings(
    rnn_rp_tree_knn_explicit = function(..., row_descent = NULL) {
      fused <<- !is.null(row_descent)
      original(..., row_descent = row_descent)
    },
    .package = "rnndescent"
  )
  for (build in list(rnnd_knn, rnnd_build)) {
    run <- function(init, margin) {
      set.seed(731)
      build(data, k = 5, init = init, margin = margin, n_trees = 2)
    }
    expected <- run("tree", "auto")
    for (args in list(c("TREE", "AUTO"), c("Tr", "Exp"))) {
      fused <- FALSE
      expect_identical(run(args[1L], args[2L]), expected)
      expect_true(fused)
    }
  }
})

test_that("tree seeding can use a different k from graph refinement", {
  data <- as.matrix(iris[1:40, 1:4])
  set.seed(42)
  seeds <- rpf_knn(
    data,
    k = 3,
    metric = "sqeuclidean",
    n_trees = 2,
    include_self = FALSE
  )
  expected <- nnd_knn(data, k = 6, metric = "sqeuclidean", init = seeds)
  rng <- .Random.seed

  set.seed(42)
  actual <- nnd_knn(
    data,
    k = 6,
    metric = "sqeuclidean",
    init = "tree",
    init_args = list(k = 3, n_trees = 2)
  )
  expect_identical(actual, expected)
  expect_identical(.Random.seed, rng)
})

test_that("building and querying an index prepare each feature input once", {
  data <- matrix(as.double(seq_len(24)), nrow = 8)
  original <- x2m
  calls <- 0L
  local_mocked_bindings(
    x2m = function(...) {
      calls <<- calls + 1L
      original(...)
    },
    .package = "rnndescent"
  )
  index <- rnnd_build(data, k = 2, n_trees = 1, n_iters = 1)
  expect_identical(calls, 1L)
  calls <- 0L
  rnnd_query(index, data, k = 2)
  expect_identical(calls, 1L)
})

test_that("index queries recheck the current stored reference on each call", {
  data <- matrix(as.double(seq_len(24)), nrow = 8)
  for (sparse in c(FALSE, TRUE)) {
    input <- if (sparse) Matrix::Matrix(data, sparse = TRUE) else data
    index <- rnnd_build(input, k = 2, n_trees = 1, n_iters = 1)
    supplied <- index$graph
    for (initializer in list(NULL, supplied)) {
      expect_no_error(rnnd_query(index, input, k = 2, init = initializer))
      bad_index <- index
      bad_index$data[1, 1] <- Inf
      before <- bad_index
      set.seed(1934)
      dqrng::dqset.seed(1934)
      rng_before <- list(
        R = .Random.seed,
        dq = dq_checkpoint(before_seed = 1934L)
      )
      expect_error(
        rnnd_query(bad_index, input, k = 2, init = initializer),
        "^reference must contain only finite numeric feature values$"
      )
      expect_identical(
        list(R = .Random.seed, dq = dq_checkpoint()),
        rng_before
      )
      expect_identical(bad_index, before)
    }
  }
})

test_that("prepared forest query handles expire after success and error", {
  data <- matrix(as.double(seq_len(24)), nrow = 8)
  index <- rnnd_build(data, k = 2, n_trees = 1, n_iters = 1)
  native_query <- getFromNamespace("rnn_query", "rnndescent")
  traversal_args <- NULL
  fail <- FALSE
  local_mocked_bindings(
    rnn_query = function(...) {
      traversal_args <<- list(...)
      if (fail) {
        stop("traversal failed")
      }
      do.call(native_query, traversal_args)
    },
    .package = "rnndescent"
  )

  expect_no_error(rnnd_query(index, data, k = 2))
  expect_error(
    do.call(native_query, traversal_args),
    "external pointer is not valid"
  )

  fail <- TRUE
  expect_error(rnnd_query(index, data, k = 2), "traversal failed")
  expect_error(
    do.call(native_query, traversal_args),
    "external pointer is not valid"
  )
})

test_that("forest metric overrides remain lazy on direct graph queries", {
  data <- matrix(seq_len(24), nrow = 8)
  graph <- brute_force_knn(data, k = 2)
  forest <- rpf_build(data, n_trees = 1)
  expect_no_error(graph_knn_query(
    data,
    data,
    graph,
    k = 2,
    init = forest,
    metric = stop("overridden metric was forced"),
    use_alt_metric = stop("overridden flag was forced")
  ))
})
