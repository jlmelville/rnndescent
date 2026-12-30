library(rnndescent)

# just one tree
# fmt: skip
expected_rpt_knn <- list(
  idx = matrix(
    c(
      1, 6, 10, 0,
      2, 7, 4, 9,
      3, 5, 8, 0,
      4, 9, 2, 7,
      5, 8, 3, 0,
      6, 1, 10, 0,
      7, 2, 4, 9,
      8, 5, 3, 0,
      9, 4, 2, 7,
      10, 6, 1, 0
    ),
    nrow = 10,
    byrow = TRUE
  ),
  dist = matrix(
    c(
      0, 0.3464102, 0.6782330, NA,
      0, 0.3000002, 0.5477225, 0.6164413,
      0, 0.3316626, 0.4690416, NA,
      0, 0.3464101, 0.5477225, 0.6708205,
      0, 0.1732050, 0.3316626, NA,
      0, 0.3464102, 0.5830952, NA,
      0, 0.3000002, 0.6708205, 0.8185353,
      0, 0.1732050, 0.4690416, NA,
      0, 0.3464101, 0.6164413, 0.8185353,
      0, 0.5830952, 0.6782330, NA
    ),
    nrow = 10,
    byrow = TRUE
  )
)

test_that("RP forests recover neighbors with Euclidean and cosine distances", {
  set.seed(1337)
  res <- rpf_knn(ui10, k = 4, leaf_size = 4, n_trees = 1)
  expect_equal(res, expected_rpt_knn, tolerance = 1e-7)

  set.seed(1337)
  res <- rpf_knn(ui10, k = 4)
  expect_equal(res$idx, ui10_nn4$idx, ignore_attr = "dimnames")
  expect_equal(
    res$dist,
    ui10_nn4$dist,
    ignore_attr = "dimnames",
    tolerance = 1e-4
  )

  set.seed(1337)
  res <- rpf_knn(ui10, k = 4, include_self = FALSE)
  expect_equal(res$idx[, 1:3], ui10_nn4$idx[, 2:4], ignore_attr = "dimnames")
  expect_equal(
    res$dist[, 1:3],
    ui10_nn4$dist[, 2:4],
    ignore_attr = "dimnames",
    tolerance = 1e-4
  )

  # euclidean
  set.seed(1337)
  res <- rpf_knn(ui10, k = 4)
  expect_equal(res$idx, ui10_nn4$idx, ignore_attr = "dimnames")
  expect_equal(
    res$dist,
    ui10_nn4$dist,
    ignore_attr = "dimnames",
    tolerance = 1e-4
  )

  # cosine
  set.seed(1337)
  uiris_rnn <- rpf_knn(uirism, 15, metric = "cosine", n_trees = 40)
  expect_equal(sum(uiris_rnn$dist), 1.347357, tolerance = 1e-3)
})


test_that("recursive leaf-only forests preserve the initial graph and RNG state", {
  x <- as.matrix(iris[c(1:12, 51:62), 1:4])
  x[1, ] <- x[2, ]
  cases <- list(
    list(data = x, metric = "euclidean", n_threads = 1L),
    list(
      data = Matrix::Matrix(x, sparse = TRUE),
      metric = "cosine",
      n_threads = 2L
    ),
    list(data = x > 3, metric = "jaccard", n_threads = 2L)
  )

  for (args in cases) {
    args <- c(
      args,
      list(
        k = 4L,
        n_trees = 5L,
        leaf_size = 3L,
        max_tree_depth = 2L,
        include_self = FALSE
      )
    )
    set.seed(472L)
    leaf_graph <- do.call(rpf_knn, args)
    leaf_rng <- .Random.seed

    set.seed(472L)
    full_graph <- do.call(rpf_knn, c(args, list(ret_forest = TRUE)))
    expect_identical(.Random.seed, leaf_rng)
    expect_identical(full_graph[c("idx", "dist")], leaf_graph)
  }
})

test_that("grouped binary forest queries preserve random routing on ties", {
  set.seed(731)
  reference <- matrix(runif(128 * 65) < 0.2, nrow = 128)
  reference[, 1] <- TRUE
  forest <- rpf_build(reference, metric = "jaccard", n_trees = 2, leaf_size = 8)
  # Every pivot is equally distant from an empty query. The last group is partial.
  query <- matrix(FALSE, nrow = 259, ncol = ncol(reference))
  search <- function(workers, cache) {
    set.seed(732)
    dqrng::dqset.seed(732L)
    rpf_knn_query(
      query,
      reference,
      forest,
      k = 3,
      cache = cache,
      n_threads = workers
    )
  }
  for (cache in c(TRUE, FALSE)) {
    expected <- search(1, cache)
    expect_gt(length(unique(expected$idx[, 1])), 1L)
    expect_identical(search(8, cache), expected)
  }
})

test_that("batched leaf updates preserve squared-Euclidean ties and tails", {
  x <- as.matrix(iris[1:11, 1:4])
  x[2, ] <- x[1, ]
  for (self in c(FALSE, TRUE)) {
    run <- function(ret_forest, threads = 2L) {
      set.seed(127L)
      dqrng::dqset.seed(127L)
      graph <- rpf_knn(
        x,
        k = 5L,
        metric = "euclidean",
        n_trees = 1L,
        leaf_size = 5L,
        max_tree_depth = 0L,
        include_self = self,
        n_threads = threads,
        ret_forest = ret_forest
      )
      list(
        graph = graph[c("idx", "dist")],
        r = .Random.seed,
        dq = dqrng::dqrng_get_state()
      )
    }
    # With zero split depth both routes visit the same single leaf.
    expect_identical(run(FALSE), run(TRUE))
    expect_identical(run(TRUE, 4L)$graph, run(TRUE, 1L)$graph)
  }
})

test_that("dense cosine leaf batches and tails agree with direct scores", {
  set.seed(931L)
  x <- matrix(rnorm(11L * 29L), nrow = 11L)
  x[1:2, ] <- 0
  x[4, ] <- -x[3, ]
  x[5, ] <- x[3, ]
  x[6, ] <- x[6, ] * 2^-66
  for (self in c(FALSE, TRUE)) {
    for (threads in c(0L, 3L)) {
      # One leaf exposes every pair, including the incomplete final batches.
      g <- rpf_knn(
        x,
        k = nrow(x) - as.integer(!self),
        metric = "cosine",
        n_trees = 1L,
        max_tree_depth = 0L,
        include_self = self,
        ret_forest = threads > 0L,
        n_threads = threads
      )
      expect_true(all(g$idx > 0L))
      expect_true(all(rowSums(g$idx == seq_len(nrow(x))) == as.integer(self)))
      expected <- knn_distances(x, g$idx, metric = "cosine")
      expect_lt(max(abs(g$dist - expected$dist)), 1e-6)
    }
  }
})

test_that("shared Euclidean splits preserve neighbors under translation", {
  # At 4097 features the 80-row root exceeds the 63-row local cutoff.
  x <- matrix(0, nrow = 80L, ncol = 4097L)
  x[, 1L] <- seq_len(nrow(x)) - 40L
  x[c(2L, 22L), 1L] <- x[c(3L, 23L), 1L]
  forest <- function(data, workers) {
    set.seed(108L)
    dqrng::dqset.seed(108L)
    rpf_knn(
      data,
      k = 8L,
      n_trees = 1L,
      leaf_size = 8L,
      max_tree_depth = 1L,
      n_threads = workers,
      metric = "euclidean",
      include_self = FALSE
    )
  }
  original <- forest(x, 2L)
  x[, 1L] <- x[, 1L] + 256
  expect_identical(forest(x, 2L), original)
  expect_identical(forest(x, 3L), original)
})

test_that("zero-padded RP splits preserve the dense seed graph at the cutoff", {
  set.seed(543L)
  x <- matrix(0, nrow = 272L, ncol = 4096L)
  # Exactly one eighth nonzero. Dropping eight zero columns crosses the cutoff
  # while keeping the projections and 64-row local subtree size the same.
  nonzero <- sample.int(nrow(x) * 4088L, length(x) %/% 8L)
  x[nonzero] <- rnorm(length(nonzero))
  dense <- x[, seq_len(4088L)]

  seed_graph <- function(data, metric) {
    set.seed(201L)
    dqrng::dqset.seed(201L)
    rpf_knn(
      data,
      k = 8L,
      metric = metric,
      use_alt_metric = FALSE,
      n_threads = 4L,
      n_trees = 5L,
      leaf_size = 12L
    )
  }
  for (metric in c("cosine", "euclidean", "sqeuclidean")) {
    expect_identical(seed_graph(x, metric), seed_graph(dense, metric))
  }
})

test_that("shared angular splits preserve leaf order across worker counts", {
  set.seed(308L)
  # At 1025 features the shared scan defers nodes with at most 255 rows.
  # Five trees also exercise a partial group of projection planes.
  x <- matrix(rnorm(900L * 1025L), nrow = 900L)
  x[1:20, ] <- 0
  x[21:40, ] <- rep(x[41L, ], each = 20L)
  run <- function(workers) {
    set.seed(710L)
    rpf_knn(
      x,
      k = 8L,
      metric = "cosine",
      n_threads = workers,
      n_trees = 5L,
      leaf_size = 12L,
      include_self = FALSE
    )
  }
  g <- run(2L)
  expect_identical(g, run(3L))
  valid <- g$idx > 0L
  expect_true(all(rowSums(valid) > 0L))
  expect_identical(is.na(g$dist), !valid)
  ids <- g$idx
  ids[!valid] <- 1L
  exact <- knn_distances(x, ids, metric = "cosine")$dist
  expect_lt(max(abs(g$dist[valid] - exact[valid])), 2e-6)
})

test_that("indexed sparse margins preserve the tree and tie RNG", {
  set.seed(712L)
  x <- matrix(
    sample(c(-2, -1, 0, 0, 0, 1, 2), 8L * 64L, replace = TRUE),
    nrow = 8L
  )
  x[, 1:2] <- 0
  x[, 3L] <- x[, 4L]
  x <- Matrix::Matrix(x, sparse = TRUE)
  x@x[1L] <- 0
  wide <- x
  # Trailing empty features select the merge without changing any support.
  wide@Dim[1L] <- 1000000L
  run <- function(data) {
    set.seed(329L)
    dqrng::dqset.seed(329L)
    graph <- rpf_knn(
      data,
      k = 4L,
      metric = "cosine",
      n_trees = 5L,
      leaf_size = 8L,
      n_threads = 2L,
      obs = "C",
      ret_forest = TRUE
    )
    list(graph = graph, r = .Random.seed, dq = dqrng::dqrng_get_state())
  }
  expect_identical(run(x), run(wide))
})

test_that("threaded RP forests preserve neighbor quality and missing entries", {
  # Excluding self from a singleton leaves no distance to correct.
  res <- rpf_knn(
    matrix(c(0, 1), nrow = 1),
    k = 1,
    metric = "jaccard",
    include_self = FALSE,
    n_threads = 2,
    n_trees = 1
  )
  expect_equal(res$idx, matrix(0L, 1, 1))
  expect_identical(is.na(res$dist), matrix(TRUE, 1, 1))

  set.seed(1337)
  partial <- rpf_knn(ui10, k = 4, leaf_size = 3, n_threads = 2, n_trees = 1)
  expect_true(any(partial$idx == 0L))
  expect_identical(is.na(partial$dist), partial$idx == 0L)

  set.seed(1337)
  res <- rpf_knn(ui10, k = 4, n_threads = 2)
  expect_equal(res$idx, ui10_nn4$idx, ignore_attr = "dimnames")
  expect_equal(
    res$dist,
    ui10_nn4$dist,
    ignore_attr = "dimnames",
    tolerance = 1e-4
  )

  # Dense Euclidean uses shared splits and has its own per-node streams.
  set.seed(1337)
  uiris_rnn <- rpf_knn(uiris, 15, n_trees = 40, n_threads = 2)
  rng <- .Random.seed
  set.seed(1337)
  replay <- rpf_knn(uiris, 15, n_trees = 40, n_threads = 2)
  expect_identical(replay, uiris_rnn)
  expect_identical(.Random.seed, rng)
  expect_gte(neighbor_overlap(uiris_rnn, brute_force_knn(uiris, 15)), 0.95)

  # cosine
  set.seed(1337)
  uiris_rnn <- rpf_knn(
    uirism,
    15,
    metric = "cosine",
    n_trees = 40,
    n_threads = 2
  )
  expect_equal(sum(uiris_rnn$dist), 1.347357, tolerance = 1e-3)
})

# R index
# fmt: skip
expected_rpf_index <- list(
  trees = list(
    list(
      hyperplanes = matrix(c(
        -0.5000000, -0.8000002, -0.2, -0.3,
        0.3000002, -0.3000002, 0.1, -0.2,
        0.0000000, 0.0000000, 0.0, 0.0,
        0.0000000, 0.0000000, 0.0, 0.0,
        0.0000000, 0.0000000, 0.0, 0.0
      ), nrow = 5, byrow = TRUE),
      offsets = c(5.7700009, -0.5550003, NA, NA, NA),
      children = matrix(c(
        1, 4,
        2, 3,
        0, 3,
        3, 7,
        7, 10
      ), nrow = 5, byrow = TRUE),
      indices = c(2, 4, 7, 1, 3, 6, 8, 0, 5, 9),
      leaf_size = 4
    )
  ),
  margin = "explicit",
  actual_metric = "sqeuclidean",
  version = "0.0.12",
  use_alt_metric = TRUE,
  original_metric = "euclidean",
  sparse = FALSE,
  type = "rnndescent:rpforest"
)

set.seed(1337)
rpf_index <- rpf_build(ui10, metric = "euclidean", n_trees = 1, leaf_size = 4)
test_that("explicit RP forests and cached queries match expected results", {
  expect_equal(rpf_index, expected_rpf_index, tolerance = 1e-7)

  # query data against itself to reproduce knn (just more slowly)
  set.seed(1337)
  rpf_query_res <-
    rpf_knn_query(
      ui10,
      ui10,
      rpf_index,
      k = 4,
      n_threads = 0,
      cache = TRUE
    )
  expect_equal(rpf_query_res, expected_rpt_knn, tolerance = 1e-7)
})

test_that("rp tree APIs reject invalid k values", {
  expect_error(rpf_knn(ui10, k = 0), "k must be")
  expect_error(rpf_knn(ui10, k = 1.5), "k must be")

  forest <- rpf_build(ui10, metric = "euclidean", n_trees = 1, leaf_size = 4)
  expect_error(
    rpf_knn_query(
      ui10,
      ui10,
      forest,
      k = 0,
      n_threads = 0,
      cache = TRUE
    ),
    "k must be"
  )
})

test_that("rp tree count controls are validated", {
  expect_error(rpf_knn(ui10, k = 4, n_trees = 1.5), "n_trees must be")
  expect_error(rpf_knn(ui10, k = 4, leaf_size = 0), "leaf_size must be")
  expect_error(rpf_build(ui10, n_trees = 1.5), "n_trees must be")
  expect_error(rpf_build(ui10, leaf_size = 0), "leaf_size must be")
  expect_error(rpf_build(ui10, leaf_size = 1.5), "leaf_size must be")
  expect_error(rpf_build(ui10, max_tree_depth = 1.5), "max_tree_depth must be")

  forest <- rpf_knn(ui10, k = 4, ret_forest = TRUE)
  expect_error(rpf_filter(forest, n_trees = 1.5), "n_trees must be")
})

test_that("rp tree APIs reject invalid n_threads values", {
  expect_error(rpf_knn(ui10, k = 4, n_threads = -1), "n_threads must be")
  expect_error(rpf_build(ui10, n_threads = 1.5), "n_threads must be")

  forest <- rpf_build(ui10, metric = "euclidean", n_trees = 1, leaf_size = 4)
  expect_error(
    rpf_knn_query(
      ui10,
      ui10,
      forest,
      k = 4,
      n_threads = -1,
      cache = TRUE
    ),
    "n_threads must be"
  )

  forest_knn <- rpf_knn(ui10, k = 4, ret_forest = TRUE)
  expect_error(rpf_filter(forest_knn, n_threads = 1.5), "n_threads must be")
})

test_that("rpf_build default tree count uses observations with column-oriented input", {
  set.seed(42)
  x <- matrix(rnorm(4 * 256), nrow = 4, ncol = 256)

  column_forest <- rpf_build(x, leaf_size = 10, n_threads = 0, obs = "C")
  row_forest <- rpf_build(t(x), leaf_size = 10, n_threads = 0, obs = "R")

  expect_equal(length(column_forest$trees), length(row_forest$trees))
  expect_equal(length(column_forest$trees), 9)
})

test_that("rp tree query rejects mismatched feature counts", {
  ref <- matrix(c(0, 0, 1, 1), nrow = 2, byrow = TRUE)
  qry <- matrix(c(0, 0, 0, 1, 1, 1), nrow = 2, byrow = TRUE)
  forest <- rpf_build(ref, metric = "euclidean", n_trees = 1, leaf_size = 2)

  expect_error(
    rpf_knn_query(qry, ref, forest, k = 1, n_threads = 0),
    "same number of features"
  )
  expect_error(
    rpf_knn_query(
      t(qry),
      t(ref),
      forest,
      k = 1,
      n_threads = 0,
      obs = "C"
    ),
    "same number of features"
  )
})

test_that("rp tree query rejects forests built for different reference data", {
  ref3 <- matrix(c(0, 0, 1, 0, 2, 0), ncol = 2, byrow = TRUE)
  ref2 <- ref3[1:2, , drop = FALSE]

  set.seed(1)
  forest3 <- rpf_build(ref3, n_trees = 1, leaf_size = 3, n_threads = 0)
  expect_error(
    rpf_knn_query(ref2, ref2, forest3, k = 2, n_threads = 0),
    "forest must describe 2 reference observations"
  )

  ref3d <- matrix(c(0, 0, 0, 1, 0, 0, 2, 0, 0), ncol = 3, byrow = TRUE)
  ref2d <- ref3d[, 1:2, drop = FALSE]

  set.seed(1)
  forest3d <- rpf_build(ref3d, n_trees = 1, leaf_size = 3, n_threads = 0)
  expect_error(
    rpf_knn_query(ref2d, ref2d, forest3d, k = 2, n_threads = 0),
    "forest must describe 2 features"
  )

  # fmt: skip
  ref3s <- Matrix::Matrix(
    c(
      1, 0, 1,
      0, 1, 2,
      1, 1, 3,
      2, 0, 4,
      0, 2, 5
    ),
    nrow = 5,
    byrow = TRUE,
    sparse = TRUE
  )
  ref2s <- ref3s[, 1:2]

  set.seed(7)
  forest3s <- rpf_build(
    ref3s,
    n_trees = 2,
    leaf_size = 2,
    margin = "explicit",
    metric = "euclidean",
    n_threads = 0
  )
  expect_error(
    rpf_knn_query(ref2s, ref2s, forest3s, k = 2, n_threads = 0),
    "forest must describe no more than 2 features"
  )
})

test_that("dot scoring preserves angular splits in explicit forests", {
  x <- as.matrix(iris[seq(1, 150, by = 5), 1:4])
  for (data in list(x, Matrix::Matrix(x, sparse = TRUE))) {
    for (method in c("build", "knn")) {
      trees <- function(alt) {
        set.seed(77)
        dqrng::dqset.seed(13L)
        args <- list(
          data = data,
          metric = "dot",
          use_alt_metric = alt,
          margin = "explicit",
          n_trees = 2,
          leaf_size = 5
        )
        if (method == "build") {
          do.call(rpf_build, args)$trees
        } else {
          do.call(rpf_knn, c(args, list(k = 3, ret_forest = TRUE)))$forest$trees
        }
      }
      plain <- trees(FALSE)
      expect_equal(plain[[1]]$offsets[1], 0)
      expect_identical(trees(TRUE), plain)
    }
  }
})

test_that("explicit-margin RP-tree builds classify dice and hamming as angular", {
  # fmt: skip
  binary_data <- matrix(
    c(
      1, 0, 0, 1,
      1, 1, 0, 0,
      0, 1, 1, 0,
      0, 0, 1, 1,
      1, 0, 1, 0,
      0, 1, 0, 1
    ),
    nrow = 6,
    byrow = TRUE
  )

  for (metric in c("dice", "hamming", "jaccard")) {
    set.seed(1337)
    msg <- capture_everything(rpf_build(
      binary_data,
      metric = metric,
      n_trees = 1,
      leaf_size = 2,
      margin = "explicit",
      n_threads = 0,
      verbose = TRUE
    ))
    expect_match(msg, "Using angular margin calculation")
  }

  set.seed(1337)
  msg <- capture_everything(rpf_build(
    binary_data,
    metric = "euclidean",
    n_trees = 1,
    leaf_size = 2,
    margin = "explicit",
    n_threads = 0,
    verbose = TRUE
  ))
  expect_match(msg, "Using euclidean margin calculation")
})

test_that("uncached RP queries match expected neighbors", {
  set.seed(1337)
  rpf_query_res <-
    rpf_knn_query(
      ui10,
      ui10,
      rpf_index,
      k = 4,
      n_threads = 0,
      cache = FALSE
    )
  expect_equal(rpf_query_res, expected_rpt_knn, tolerance = 1e-7)
})

test_that("returned RP forests match builds and descent initialization", {
  # return forest with knn
  set.seed(1337)
  rpf_knnf <-
    rpf_knn(
      ui10,
      k = 4,
      metric = "euclidean",
      n_trees = 1,
      ret_forest = TRUE,
      leaf_size = 4
    )
  expect_equal(rpf_knnf$forest, expected_rpf_index, tolerance = 1e-7)
  expect_equal(
    list(idx = rpf_knnf$idx, dist = rpf_knnf$dist),
    expected_rpt_knn,
    ignore_attr = "dimnames",
    tolerance = 1e-7
  )

  set.seed(1337)
  nnd_with_tree <-
    nnd_knn(
      ui10,
      k = 4,
      ret_forest = TRUE,
      init = "tree",
      init_args = list(n_trees = 1, leaf_size = 4)
    )
  expect_equal(nnd_with_tree$forest, expected_rpf_index, tolerance = 1e-7)

  # handle alt metric
  set.seed(1337)
  nnd_with_tree <-
    nnd_knn(
      ui10,
      k = 4,
      ret_forest = TRUE,
      init = "tree",
      use_alt_metric = FALSE,
      init_args = list(n_trees = 1, leaf_size = 4)
    )
  rpf_index_no_alt <- expected_rpf_index
  rpf_index_no_alt$use_alt_metric <- FALSE
  rpf_index_no_alt$actual_metric <- "euclidean"
  expect_equal(nnd_with_tree$forest, rpf_index_no_alt, tolerance = 1e-7)
})


test_that("can't pass mismatched forest and nn to filter", {
  iris_knn_with_forest <-
    rpf_knn(iris[1:50, ], k = 15, ret_forest = TRUE)
  iris_query_virginica <-
    rpf_knn_query(
      query = iris[51:150, ],
      reference = iris[1:50, ],
      forest = iris_knn_with_forest$forest,
      k = 15
    )

  iris_forest <- rpf_build(iris, leaf_size = 15)
  expect_error(
    rpf_filter(
      nn = iris_query_virginica,
      forest = iris_forest,
      n_trees = 1
    ),
    "Mismatched"
  )
})

test_that("rpf_filter validates neighbor graph contents", {
  forest_knn <- rpf_knn(ui10, k = 4, ret_forest = TRUE, n_threads = 0)

  bad_idx <- forest_knn
  bad_idx$idx[1, 1] <- nrow(bad_idx$idx) + 1L
  expect_error(
    rpf_filter(bad_idx, n_trees = 1, n_threads = 0),
    "NN graph indices must be between 1 and 10 or 0"
  )

  bad_missing <- forest_knn
  bad_missing$idx[1, 1] <- 0L
  expect_error(
    rpf_filter(bad_missing, n_trees = 1, n_threads = 0),
    "NN graph must use idx = 0 and dist = NA together"
  )

  bad_format <- forest_knn
  bad_format$dist <- NULL
  expect_error(
    rpf_filter(bad_format, n_trees = 1, n_threads = 0),
    "NN graph must contain 'dist' matrix"
  )
})

test_that("rp tree query validates malformed forest objects", {
  forest <- rpf_build(ui6, n_trees = 1, leaf_size = 3, n_threads = 0)

  expect_error(
    rpf_knn_query(ui4, ui6, forest = TRUE, k = 4, n_threads = 0),
    "'forest' must be a list",
    fixed = TRUE
  )

  missing_margin <- forest
  missing_margin$margin <- NULL
  expect_error(
    rpf_knn_query(ui4, ui6, forest = missing_margin, k = 4, n_threads = 0),
    "'forest' must contain a 'margin' component",
    fixed = TRUE
  )

  sparse_flag <- forest
  sparse_flag$sparse <- TRUE
  expect_error(
    rpf_knn_query(ui4, ui6, forest = sparse_flag, k = 4, n_threads = 0),
    "A sparse forest cannot be used with a dense 'reference'",
    fixed = TRUE
  )

  dense_flag <- forest
  dense_flag$sparse <- FALSE
  expect_error(
    rpf_knn_query(
      ui10sp4,
      ui10sp6,
      forest = dense_flag,
      k = 4,
      n_threads = 0
    ),
    "A dense forest cannot be used with a sparse 'reference'",
    fixed = TRUE
  )

  missing_trees <- forest
  missing_trees$trees <- list()
  expect_error(
    rpf_knn_query(ui4, ui6, forest = missing_trees, k = 4, n_threads = 0),
    "'forest$trees' must be a non-empty list",
    fixed = TRUE
  )

  missing_hyperplanes <- forest
  missing_hyperplanes$trees[[2]] <- missing_hyperplanes$trees[[1]]
  missing_hyperplanes$trees[[2]]$hyperplanes <- NULL
  expect_error(
    rpf_knn_query(ui4, ui6, forest = missing_hyperplanes, k = 4, n_threads = 0),
    "Explicit dense forest tree 2 must contain 'hyperplanes'",
    fixed = TRUE
  )

  internal <- which(!is.na(forest$trees[[1]]$offsets))[1L]
  cyclic <- forest
  cyclic$trees[[1]]$children[internal, 1L] <- internal - 1L
  expect_error(
    rpf_knn_query(ui4, ui6, forest = cyclic, k = 4, n_threads = 0),
    "Invalid child topology"
  )

  expect_error(
    rpf_filter(brute_force_knn(ui6, k = 3), forest = cyclic),
    "Invalid child topology"
  )

  deep_forest <- rpf_build(
    ui10,
    n_trees = 1,
    leaf_size = 2,
    n_threads = 0
  )
  internal_nodes <- which(!is.na(deep_forest$trees[[1]]$offsets))
  descendant <- internal_nodes[internal_nodes > 1L][1L]
  ancestor_cycle <- deep_forest
  ancestor_cycle$trees[[1]]$children[descendant, 1L] <- 0L
  expect_error(
    rpf_knn_query(
      ui10[1:4, , drop = FALSE],
      ui10,
      forest = ancestor_cycle,
      k = 4,
      n_threads = 0
    ),
    "Invalid child topology"
  )

  bad_child <- forest
  bad_child$trees[[1]]$children[internal, 1L] <-
    nrow(bad_child$trees[[1]]$children)
  expect_error(
    rpf_knn_query(ui4, ui6, forest = bad_child, k = 4, n_threads = 0),
    "Invalid child topology"
  )

  bad_shape <- forest
  bad_shape$trees[[1]]$offsets <- bad_shape$trees[[1]]$offsets[-1L]
  expect_error(
    rpf_knn_query(ui4, ui6, forest = bad_shape, k = 4, n_threads = 0),
    "Invalid explicit search tree dimensions",
    fixed = TRUE
  )

  leaf <- which(is.na(forest$trees[[1]]$offsets))[1L]
  bad_leaf <- forest
  bad_leaf$trees[[1]]$children[leaf, 2L] <-
    length(bad_leaf$trees[[1]]$indices) + 1L
  expect_error(
    rpf_knn_query(ui4, ui6, forest = bad_leaf, k = 4, n_threads = 0),
    "Invalid search tree leaf range"
  )

  bad_member <- forest
  bad_member$trees[[1]]$indices[1L] <-
    length(bad_member$trees[[1]]$indices)
  expect_error(
    rpf_knn_query(ui4, ui6, forest = bad_member, k = 4, n_threads = 0),
    "Invalid reference index in search tree members"
  )
})

test_that("rp tree query validates implicit and sparse forest storage", {
  implicit <- rpf_build(
    ui6,
    n_trees = 1,
    leaf_size = 3,
    margin = "implicit",
    n_threads = 0
  )
  bad_normal <- implicit
  internal <- which(bad_normal$trees[[1]]$normal_indices[, 1L] != -1L)[1L]
  bad_normal$trees[[1]]$normal_indices[internal, 1L] <- nrow(ui6)
  expect_error(
    rpf_knn_query(ui4, ui6, forest = bad_normal, k = 4, n_threads = 0),
    "Invalid reference index in search tree normal"
  )

  sparse <- rpf_build(
    ui10sp6,
    n_trees = 1,
    leaf_size = 2,
    margin = "explicit",
    n_threads = 0
  )
  bad_ptr <- sparse
  bad_ptr$trees[[1]]$hyperplanes_ptr[1L] <- -1L
  expect_error(
    rpf_knn_query(
      ui10sp4,
      ui10sp6,
      forest = bad_ptr,
      k = 4,
      n_threads = 0
    ),
    "Invalid sparse storage"
  )
})

test_that("rpf_filter validates missing and empty forests", {
  nn <- brute_force_knn(ui10, k = 4, n_threads = 0)
  expect_error(
    rpf_filter(nn, n_threads = 0),
    "Provide 'forest' directly or in 'nn$forest'",
    fixed = TRUE
  )

  forest_knn <- rpf_knn(ui10, k = 4, ret_forest = TRUE, n_threads = 0)
  forest_knn$forest$trees <- list()
  expect_error(
    rpf_filter(forest_knn, n_threads = 0),
    "'forest$trees' must contain at least one tree",
    fixed = TRUE
  )
})

test_that("explicit and implicit RP margins reproduce expected results", {
  set.seed(1337)
  expect_equal(
    rpf_build(ui10, metric = "euclidean", leaf_size = 4, n_threads = 0),
    rpf_index_ls4e,
    tolerance = 1e-7
  )

  # implicit margin
  set.seed(1337)
  rpi_knn <- rpf_knn(
    uirism[1:20, ],
    k = 4,
    verbose = FALSE,
    n_threads = 0,
    n_trees = 2,
    margin = "implicit"
  )
  set.seed(1337)
  rpe_knn <- rpf_knn(
    uirism[1:20, ],
    k = 4,
    verbose = FALSE,
    n_threads = 0,
    n_trees = 2,
    margin = "explicit"
  )
  expect_equal(rpe_knn$dist, rpi_knn$dist)
})

test_that("RP splits replace only a colliding second pivot", {
  root_pivots <- function(seed) {
    set.seed(seed)
    forest <- rpf_build(
      matrix(1:4, ncol = 1),
      n_trees = 1,
      leaf_size = 3,
      margin = "implicit"
    )
    forest$trees[[1]]$normal_indices[1, ]
  }

  # The zero-based draws are (0, 0) and (0, 1), respectively.
  expect_identical(root_pivots(3L), c(0L, 3L))
  expect_identical(root_pivots(1L), c(0L, 1L))
})

test_that("implicit RP forests and queries match expected results", {
  # fmt: skip
  expected_rpfi_index <- list(
    trees = list(list(
      normal_indices = matrix(c(
        4, 0,
        4, 1,
        -1, -1,
        -1, -1,
        -1, -1
      ), nrow = 5, byrow = TRUE),
      children = matrix(c(
        1, 4,
        2, 3,
        0, 3,
        3, 7,
        7, 10
      ), nrow = 5, byrow = TRUE),
      indices = c(2, 4, 7, 1, 3, 6, 8, 0, 5, 9),
      leaf_size = 4
    )),
    margin = "implicit",
    actual_metric = "sqeuclidean",
    version = "0.0.12",
    use_alt_metric = TRUE,
    original_metric = "euclidean",
    sparse = FALSE,
    type = "rnndescent:rpforest"
  )
  set.seed(1337)
  rpf_knn2df <- rpf_knn(
    ui10,
    k = 4,
    metric = "euclidean",
    n_trees = 1,
    ret_forest = TRUE,
    leaf_size = 4,
    margin = "implicit"
  )
  expect_equal(
    list(idx = rpf_knn2df$idx, dist = rpf_knn2df$dist),
    expected_rpt_knn,
    tolerance = 1e-7
  )
  expect_equal(rpf_knn2df$forest, expected_rpfi_index)

  set.seed(1337)
  rpfi_query_res <-
    rpf_knn_query(
      ui10,
      ui10,
      rpf_knn2df$forest,
      k = 4,
      n_threads = 0,
      cache = TRUE
    )
  expect_equal(rpfi_query_res, expected_rpt_knn, tolerance = 1e-7)
})


test_that("filtering RP forests preserves tree contents and metadata", {
  for (margin in c("explicit", "implicit")) {
    set.seed(1337)
    graph <- rpf_knn(
      ui10,
      k = 4,
      n_trees = 3,
      ret_forest = TRUE,
      leaf_size = 4,
      margin = margin
    )
    expected <- graph$forest
    expect_length(expected$trees, 3)
    expected$trees <- expected$trees[1L]
    expect_equal(rpf_filter(graph, n_trees = 1), expected)
  }
})

test_that("filtering ranks multiple trees by leaf overlap", {
  graph <- brute_force_knn(ui10, k = 4)
  for (forest in list(rpf_index_ls4e, rpf_index_ls4i)) {
    # These four fixed partitions have 22, 32, 23 and 26 neighbor overlaps.
    forest$trees <- forest$trees[c(2L, 4L, 3L, 1L)]
    expected <- forest
    expected$trees <- forest$trees[c(2L, 4L)]
    expect_equal(
      rpf_filter(graph, forest, n_trees = 2, n_threads = 2),
      expected
    )
  }
})

test_that("implicit RP builds respect alternative metric selection", {
  set.seed(1337)
  expect_equal(
    rpf_build(
      ui10,
      metric = "euclidean",
      leaf_size = 4,
      margin = "implicit",
      n_threads = 0
    ),
    rpf_index_ls4i,
    tolerance = 1e-7
  )

  set.seed(1337)
  rpf_index_ls4i_no_alt <- rpf_index_ls4i
  rpf_index_ls4i_no_alt$use_alt_metric <- FALSE
  rpf_index_ls4i_no_alt$actual_metric <- "euclidean"

  expect_equal(
    rpf_build(
      ui10,
      metric = "euclidean",
      use_alt_metric = FALSE,
      leaf_size = 4,
      margin = "implicit",
      n_threads = 0
    ),
    rpf_index_ls4i_no_alt,
    tolerance = 1e-7
  )
})

test_that("cosine RP queries agree across margins and caching options", {
  # cosine test
  set.seed(1337)
  uiriscos <-
    rpf_knn(
      uirism,
      k = 15,
      metric = "cosine",
      n_threads = 0,
      ret_forest = TRUE,
      n_trees = 1
    )
  set.seed(1337)
  uiriscosq <-
    rpf_knn_query(
      uirism,
      uirism,
      uiriscos$forest,
      k = 15,
      n_threads = 0,
    )
  # handle ties where indices swap places
  expect_equal(sum(uiriscos$idx - uiriscosq$idx), 0)

  # test uncached
  uiriscosq_nocache <- rpf_knn_query(
    uirism,
    uirism,
    uiriscos$forest,
    k = 15,
    n_threads = 2,
    cache = FALSE
  )
  expect_equal(sum(uiriscos$idx - uiriscosq_nocache$idx), 0)

  set.seed(1337)
  uiriscosi <-
    rpf_knn(
      uirism,
      k = 15,
      metric = "cosine",
      n_threads = 0,
      ret_forest = TRUE,
      margin = "implicit",
      n_trees = 1
    )
  set.seed(1337)
  uiriscosiq <-
    rpf_knn_query(
      uirism,
      uirism,
      uiriscosi$forest,
      k = 15,
      n_threads = 0,
    )
  expect_equal(sum(uiriscosi$idx - uiriscosq$idx), 0)
  expect_equal(sum(uiriscosi$idx - uiriscosiq$idx), 0)
})

test_that("graph queries accept RP forests as initialization", {
  set.seed(1337)
  ui6f <- rpf_knn(
    ui6,
    k = 4,
    leaf_size = 3,
    ret_forest = TRUE
  )
  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6f,
    query = ui4,
    init = ui6f$forest,
    k = 4
  )
  expect_equal(sum(qnbrs4$dist), ui4q_edsum, tolerance = 1e-6)
})

test_that("binary data", {
  # euclidean forces conversion to float data
  set.seed(1337)
  bin_euc_imp <- rpf_knn(lbitdata, k = 4, margin = "implicit")
  set.seed(1337)
  bin_euc_exp <- rpf_knn(lbitdata, k = 4, margin = "explicit")
  expect_equal(bin_euc_imp, bin_euc_exp)

  set.seed(1337)
  bin_jac_imp <- rpf_knn(
    lbitdata,
    k = 4,
    margin = "implicit",
    metric = "jaccard"
  )
  set.seed(1337)
  bin_jac_exp <- rpf_knn(
    lbitdata,
    k = 4,
    margin = "explicit",
    metric = "jaccard"
  )
  expect_equal(bin_jac_imp, bin_jac_exp)
  set.seed(1337)
  bin_jac_aut <- rpf_knn(lbitdata, k = 4, margin = "auto", metric = "jaccard")
  expect_equal(bin_jac_aut, bin_jac_imp)

  set.seed(1337)
  euc_forest_i <- rpf_build(lbitdata, leaf_size = 10, margin = "implicit")
  bin_euc_impq <-
    rpf_knn_query(
      query = lbitdata,
      reference = lbitdata,
      forest = euc_forest_i,
      k = 4
    )
  expect_equal(bin_euc_impq, bin_euc_imp)

  set.seed(1337)
  euc_forest_e <- rpf_build(lbitdata, leaf_size = 10, margin = "explicit")
  bin_euc_expq <-
    rpf_knn_query(
      query = lbitdata,
      reference = lbitdata,
      forest = euc_forest_e,
      k = 4
    )
  expect_equal(bin_euc_expq, bin_euc_exp)

  set.seed(1337)
  euc_forest_a <- rpf_build(lbitdata, leaf_size = 10, margin = "auto")
  bin_euc_autq <-
    rpf_knn_query(
      query = lbitdata,
      reference = lbitdata,
      forest = euc_forest_a,
      k = 4
    )
  expect_equal(bin_euc_autq, bin_euc_exp)
})

test_that("sparse implicit margin", {
  set.seed(1337)
  dknn <- rpf_knn(ui10z, k = 4, leaf_size = 3, n_trees = 2, margin = "implicit")
  set.seed(1337)
  sknn <- rpf_knn(
    ui10sp,
    k = 4,
    leaf_size = 3,
    n_trees = 2,
    margin = "implicit"
  )
  expect_equal(sknn, dknn, tolerance = 1e-6)

  set.seed(1337)
  dknn <- rpf_knn(
    ui10z,
    k = 4,
    leaf_size = 3,
    n_trees = 2,
    margin = "implicit",
    ret_forest = TRUE
  )
  set.seed(1337)
  sknn <- rpf_knn(
    ui10sp,
    k = 4,
    leaf_size = 3,
    n_trees = 2,
    margin = "implicit",
    ret_forest = TRUE
  )
  expect_equal(
    list(idx = sknn$idx, dist = sknn$dist),
    list(idx = dknn$idx, dist = dknn$dist),
    tolerance = 1e-6
  )
  dknn$forest$sparse <- TRUE
  expect_equal(sknn$forest, dknn$forest)

  set.seed(1337)
  dforest <- rpf_build(
    ui10z,
    leaf_size = 3,
    n_trees = 2,
    margin = "implicit",
    metric = "cosine"
  )
  set.seed(1337)
  sforest <- rpf_build(
    ui10sp,
    leaf_size = 3,
    n_trees = 2,
    margin = "implicit",
    metric = "cosine"
  )
  expect_equal(sforest$actual_metric, "cosine")
  expect_true(sforest$sparse)
  sforest$sparse <- FALSE
  expect_equal(sforest, dforest, tolerance = 1e-6)

  set.seed(1337)
  dforest6 <- rpf_build(
    ui10z6,
    leaf_size = 3,
    n_trees = 2,
    margin = "implicit",
    metric = "cosine"
  )
  set.seed(1337)
  dquery4 <- rpf_knn_query(
    query = ui10z4,
    reference = ui10z6,
    forest = dforest6,
    k = 4
  )
  expect_error(
    squery4 <- rpf_knn_query(
      query = ui10sp4,
      reference = ui10sp6,
      forest = dforest6,
      k = 4
    ),
    "dense forest"
  )
  # hack the forest to force it to work with sparse
  dforest6$sparse <- TRUE
  set.seed(1337)
  squery4 <- rpf_knn_query(
    query = ui10sp4,
    reference = ui10sp6,
    forest = dforest6,
    k = 4
  )
  expect_equal(squery4, dquery4, tolerance = 1e-4)

  set.seed(1337)
  sforest6 <- rpf_build(
    ui10sp6,
    leaf_size = 3,
    n_trees = 2,
    margin = "implicit",
    metric = "cosine"
  )
  set.seed(1337)
  squery4b <- rpf_knn_query(
    query = ui10sp4,
    reference = ui10sp6,
    forest = sforest6,
    k = 4
  )
  expect_equal(squery4b, squery4, tolerance = 1e-5)

  set.seed(1337)
  squery4b <- rpf_knn_query(
    query = ui10sp4,
    reference = ui10sp6,
    forest = sforest6,
    k = 4,
    cache = FALSE
  )
  expect_equal(squery4b, squery4, tolerance = 1e-5)
})

test_that("rp tree APIs normalize non-dgC sparse inputs", {
  data_r <- methods::as(ui10sp, "RsparseMatrix")

  set.seed(1337)
  expected_knn <- rpf_knn(ui10sp, k = 4, n_trees = 1, leaf_size = 4)
  set.seed(1337)
  observed_knn <- rpf_knn(data_r, k = 4, n_trees = 1, leaf_size = 4)
  expect_equal(observed_knn, expected_knn, tolerance = 1e-6)

  set.seed(1337)
  expected_forest <- rpf_build(
    ui10sp,
    metric = "euclidean",
    n_trees = 1,
    leaf_size = 4
  )
  set.seed(1337)
  observed_forest <- rpf_build(
    data_r,
    metric = "euclidean",
    n_trees = 1,
    leaf_size = 4
  )
  expect_equal(observed_forest, expected_forest, tolerance = 1e-6)

  set.seed(1337)
  expected_query <- rpf_knn_query(
    ui10sp,
    ui10sp,
    expected_forest,
    k = 4,
    n_threads = 0,
    cache = TRUE
  )
  set.seed(1337)
  observed_query <- rpf_knn_query(
    data_r,
    data_r,
    expected_forest,
    k = 4,
    n_threads = 0,
    cache = TRUE
  )
  expect_equal(observed_query, expected_query, tolerance = 1e-6)
})


test_that("sparse margins accumulate products starting with the offset", {
  reference <- Matrix::drop0(rbind(c(0, 0, 0), c(1, 1, 1)))
  query <- Matrix::drop0(matrix(c(1, 1, 1), nrow = 1))
  set.seed(42)
  forest <- rpf_build(
    reference,
    n_trees = 1,
    leaf_size = 1,
    margin = "explicit"
  )
  tree <- forest$trees[[1]]
  # The offset rounds away on the first addition. Adding it last would
  # change the margin from -0.25 to 0.25 and visit the other leaf.
  tree$offsets[1] <- 0.5
  tree$hyperplanes_ind <- 0:2
  tree$hyperplanes_data <- c(1e8, -1e8, -0.25)
  tree$hyperplanes_ptr <- c(0L, 3L, 3L, 3L)
  forest$trees[[1]] <- tree
  right_leaf <- tree$children[1, 2] + 1L
  right_index <- tree$indices[tree$children[right_leaf, 1] + 1L] + 1L
  result <- rpf_knn_query(query, reference, forest = forest, k = 1)
  expect_equal(result$idx, matrix(right_index))

  # Older serialized forests include unused feature-length arrays at leaves.
  tree$hyperplanes_ind <- c(tree$hyperplanes_ind, rep(0L, 6))
  tree$hyperplanes_data <- c(tree$hyperplanes_data, rep(0, 6))
  tree$hyperplanes_ptr <- c(0L, 3L, 6L, 9L)
  forest$trees[[1]] <- tree
  expect_equal(rpf_knn_query(query, reference, forest = forest, k = 1), result)
})

test_that("sparse explicit margin", {
  set.seed(1337)
  dknn <- rpf_knn(ui10z, k = 4, leaf_size = 3, n_trees = 2, margin = "explicit")
  set.seed(1337)
  sknn <- rpf_knn(
    ui10sp,
    k = 4,
    leaf_size = 3,
    n_trees = 2,
    margin = "explicit"
  )
  expect_equal(sknn, dknn, tolerance = 1e-6)

  # implict and explicit should give the same results for euclidean
  set.seed(1337)
  siknn <- rpf_knn(
    ui10sp,
    k = 4,
    leaf_size = 3,
    n_trees = 2,
    margin = "implicit"
  )
  expect_equal(siknn, sknn)

  set.seed(1337)
  sknn6 <- rpf_knn(
    ui10sp6,
    k = 4,
    leaf_size = 2,
    n_trees = 2,
    ret_forest = TRUE
  )
  set.seed(1337)
  sforest6 <- rpf_build(ui10sp6, leaf_size = 2, n_trees = 2)
  expect_equal(sforest6$margin, "explicit")
  expect_equal(sknn6$forest$margin, "explicit")
  expect_equal(sforest6, sknn6$forest)
  for (tree in sforest6$trees) {
    leaf <- is.nan(tree$offsets)
    expect_true(any(!leaf))
    expect_true(all(diff(tree$hyperplanes_ptr)[leaf] == 0L))
  }

  s6_ff <- rpf_filter(sknn6)
  expect_equal(length(s6_ff$trees), 1)
  expect_equal(s6_ff$trees[[1]], sknn6$forest$trees[[1]])

  set.seed(1337)
  res_forest <- rpf_knn_query(ui10sp4, ui10sp6, forest = sforest6, k = 4)
  set.seed(1337)
  res_knnforest <- rpf_knn_query(ui10sp4, ui10sp6, forest = sknn6$forest, k = 4)
  expect_equal(res_forest, res_knnforest)

  missing_hyperplanes <- sforest6
  missing_hyperplanes$trees[[2]]$hyperplanes_ind <- NULL
  expect_error(
    rpf_knn_query(
      ui10sp4,
      ui10sp6,
      forest = missing_hyperplanes,
      k = 4,
      n_threads = 0
    ),
    "Explicit sparse forest tree 2 must contain 'hyperplanes_ind'",
    fixed = TRUE
  )

  set.seed(1337)
  dknn6 <- rpf_knn(
    ui10z6,
    k = 4,
    leaf_size = 2,
    n_trees = 2,
    margin = "explicit",
    ret_forest = TRUE
  )
  set.seed(1337)
  res_dknn <- rpf_knn_query(ui10z4, ui10z6, forest = dknn6$forest, k = 4)
  expect_equal(res_forest, res_dknn)

  # uncached
  set.seed(1337)
  res_dknn_nocache <- rpf_knn_query(
    ui10z4,
    ui10z6,
    forest = dknn6$forest,
    k = 4,
    cache = FALSE
  )
  expect_equal(res_forest, res_dknn_nocache)

  # implict and explicit should give the same results for cosine also
  set.seed(1337)
  secknn <- rpf_knn(
    ui10sp,
    k = 4,
    leaf_size = 3,
    n_trees = 2,
    margin = "explicit",
    metric = "cosine"
  )
  set.seed(1337)
  sicknn <- rpf_knn(
    ui10sp,
    k = 4,
    leaf_size = 3,
    n_trees = 2,
    margin = "implicit",
    metric = "cosine"
  )
  expect_equal(secknn, sicknn)

  set.seed(1337)
  sacknn <- rpf_knn(
    ui10sp,
    k = 4,
    leaf_size = 3,
    n_trees = 2,
    margin = "explicit",
    metric = "cosine",
    use_alt_metric = FALSE
  )
  expect_equal(sacknn, secknn, tolerance = 1e-4)
})

test_that("tree search keeps one random stream per query across split ties", {
  # All queries hit the root margin. The last parallel batch is incomplete.
  reference <- rbind(c(-1, -1), c(1, 1))
  query <- matrix(0, 131L, 2L)
  search <- function(threads) {
    set.seed(71)
    dqrng::dqset.seed(72L)
    result <- rpf_knn_query(
      query,
      reference,
      forest,
      k = 1,
      n_threads = threads
    )
    list(result, .Random.seed, dqrng::dqrng_get_state())
  }
  for (sparse in c(FALSE, TRUE)) {
    if (sparse) {
      reference <- Matrix::drop0(reference)
      query <- Matrix::drop0(query)
    }
    for (margin in c("explicit", "implicit")) {
      forest <- rpf_build(
        reference,
        n_trees = 1,
        leaf_size = 1,
        margin = margin
      )
      expected <- search(1L)
      expect_setequal(as.vector(expected[[1L]]$idx), 1:2)
      expect_identical(search(4L), expected)
    }
  }
})
