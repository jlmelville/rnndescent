library(rnndescent)

# fmt: skip
cor_index <- matrix(
  c(
    1, 3, 6, 8, 5, 7, 4, 9, 10, 2,
    2, 10, 9, 4, 8, 3, 1, 6, 5, 7,
    3, 1, 8, 6, 5, 7, 9, 4, 10, 2,
    4, 9, 8, 10, 3, 1, 6, 2, 5, 7,
    5, 7, 6, 1, 3, 8, 4, 9, 10, 2,
    6, 5, 7, 1, 3, 8, 4, 9, 10, 2,
    7, 5, 6, 1, 3, 8, 4, 9, 10, 2,
    8, 3, 4, 1, 9, 6, 5, 10, 7, 2,
    9, 4, 10, 8, 2, 3, 1, 6, 5, 7,
    10, 9, 4, 2, 8, 3, 1, 6, 5, 7
  ),
  byrow = TRUE, ncol = 10, nrow = 10
)
# fmt: skip
cor_dist <- matrix(
  c(
    0.00000000e+00, 2.60889537e-05, 4.13946853e-04, 4.61852891e-04,
    6.52668500e-04, 1.18880691e-03, 1.83154822e-03, 1.92335771e-03,
    3.44803882e-03, 4.00133876e-03,
    0.00000000e+00, 9.67144550e-04, 1.45365862e-03, 2.60336976e-03,
    2.88194472e-03, 3.39291433e-03, 4.00133876e-03, 6.40810993e-03,
    7.76732119e-03, 9.27944638e-03,
    0.00000000e+00, 2.60889537e-05, 3.95491414e-04, 6.22703492e-04,
    9.38868047e-04, 1.56232107e-03, 1.64390757e-03, 1.66652079e-03,
    3.01440442e-03, 3.39291433e-03,
    0.00000000e+00, 1.66690505e-04, 4.54440488e-04, 6.93152364e-04,
    1.66652079e-03, 1.83154822e-03, 2.16742062e-03, 2.60336976e-03,
    3.28117923e-03, 3.86063303e-03,
    0.00000000e+00, 8.60443273e-05, 1.16680316e-04, 6.52668500e-04,
    9.38868047e-04, 1.49684289e-03, 3.28117923e-03, 3.96913822e-03,
    6.23882524e-03, 7.76732119e-03,
    0.00000000e+00, 1.16680316e-04, 2.77394147e-04, 4.13946853e-04,
    6.22703492e-04, 8.21174669e-04, 2.16742062e-03, 2.78434617e-03,
    4.73942264e-03, 6.40810993e-03,
    1.11022302e-16, 8.60443273e-05, 2.77394147e-04, 1.18880691e-03,
    1.56232107e-03, 2.04787836e-03, 3.86063303e-03, 4.78602797e-03,
    7.27277830e-03, 9.27944638e-03,
    0.00000000e+00, 3.95491414e-04, 4.54440488e-04, 4.61852891e-04,
    5.93789371e-04, 8.21174669e-04, 1.49684289e-03, 1.62634825e-03,
    2.04787836e-03, 2.88194472e-03,
    0.00000000e+00, 1.66690505e-04, 2.60225275e-04, 5.93789371e-04,
    1.45365862e-03, 1.64390757e-03, 1.92335771e-03, 2.78434617e-03,
    3.96913822e-03, 4.78602797e-03,
    0.00000000e+00, 2.60225275e-04, 6.93152364e-04, 9.67144550e-04,
    1.62634825e-03, 3.01440442e-03, 3.44803882e-03, 4.73942264e-03,
    6.23882524e-03, 7.27277830e-03
  ),
  byrow = TRUE, ncol = 10, nrow = 10
)

test_that("correlation neighbors match the expected indices and distances", {
  res <- brute_force_knn(uirism[1:10, ], k = 10, metric = "correlation")
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)

  res <- random_knn(uirism[1:10, ], k = 10, metric = "correlation")
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)

  res <- nnd_knn(uirism[1:10, ], k = 10, metric = "correlation")
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)

  res <- graph_knn_query(
    reference = uirism[1:10, ],
    query = uirism[1:10, ],
    reference_graph = res,
    k = 10,
    metric = "correlation"
  )
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)

  res <- brute_force_knn_query(
    reference = uirism[1:10, ],
    query = uirism[1:10, ],
    k = 10,
    metric = "correlation"
  )
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)

  res <- random_knn_query(
    reference = uirism[1:10, ],
    query = uirism[1:10, ],
    k = 10,
    metric = "correlation"
  )
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)
})


test_that("correlation vector conventions agree across dense and sparse data", {
  query <- rbind(
    zero = c(0, 0, 0),
    constants = c(1, 1, 1),
    zero_constant = c(0, 0, 0),
    zero_variable = c(0, 0, 0),
    constant_variable = c(1, 1, 1),
    constant_nonzero_mean = c(1, 1, 1),
    identical = c(-1, 0, 1),
    opposite = c(-1, 0, 1),
    orthogonal = c(-1, 0, 1)
  )
  reference <- rbind(
    c(0, 0, 0),
    c(2, 2, 2),
    c(2, 2, 2),
    c(-1, 0, 1),
    c(-1, 0, 1),
    c(2, 0, 1),
    c(-1, 0, 1),
    c(1, 0, -1),
    c(1, -2, 1)
  )
  expected <- c(0, 0, 0, 1, 1, 1, 0, 2, 1)
  for (sparse in c(FALSE, TRUE)) {
    for (i in seq_len(nrow(query))) {
      q <- query[i, , drop = FALSE]
      r <- reference[i, , drop = FALSE]
      if (sparse) {
        q <- Matrix::drop0(q)
        r <- Matrix::drop0(r)
      }
      result <- brute_force_knn_query(
        q,
        r,
        k = 1,
        metric = "correlation",
        n_threads = 0
      )
      info <- paste(rownames(query)[i], "sparse =", sparse)
      expect_equal(result$idx, matrix(1L), info = info)
      expect_equal(
        as.vector(result$dist),
        expected[i],
        tolerance = 1e-6,
        info = info
      )
    }
  }

  stored_zero <- Matrix::sparseMatrix(i = 1, j = 1, x = 0, dims = c(1, 3))
  result <- brute_force_knn_query(
    stored_zero,
    stored_zero,
    k = 1,
    metric = "correlation",
    n_threads = 0
  )
  expect_equal(result$idx, matrix(1L))
  expect_equal(result$dist, matrix(0))
})


test_that("correlation centers represented values about a fractional mean", {
  # Both levels fit in a float, but their mean does not.
  query <- rbind(1e7 + rep(0:1, 128))
  reference <- rbind(rev(query), rep(c(0, 0, 1, 1), 64))
  for (input in list(identity, Matrix::drop0)) {
    q <- input(query)
    x <- input(reference)
    index <- rnnd_build(x, k = 2, metric = "correlation", n_trees = 1)
    for (g in list(
      brute_force_knn_query(q, x, k = 2, metric = "correlation"),
      rnnd_query(index, q, k = 2),
      rnnd_query(rnnd_prepare(index), q, k = 2)
    )) {
      expect_equal(as.vector(g$idx), c(2L, 1L))
      expect_equal(as.vector(g$dist), c(1, 2))
    }

    constants <- brute_force_knn_query(
      input(matrix(0.1, 1, 10)),
      input(rbind(rep(0.3, 10), rep(0:1, 5))),
      k = 2,
      metric = "correlation"
    )
    expect_equal(as.vector(constants$dist), c(0, 1))
  }
})

test_that("correlation separates a small change from an exact match", {
  a <- c(1, 2, 3)
  x <- rbind(a, 3 * a, c(1, 2, 3 + 2^-19))
  for (data in list(x, Matrix::drop0(x))) {
    g <- brute_force_knn(data, k = 3, metric = "correlation")
    expect_setequal(g$idx[1, 1:2], 1:2)
    expect_equal(g$dist[1, 1:2], c(0, 0))
    expect_gt(g$dist[1, 3], 0)
  }
})

test_that("correlation centers each query independently during traversal", {
  x <- 1e7 + rep(0:1, 128)
  z <- rep(c(0, 0, 1, 1), 64)
  query <- rbind(x, 2 * rep(1:0, 128), rep(0.1, length(x)))
  # All start at distance one. The same candidates are anticorrelated
  # with the first query, parallel to the second and tied for the third.
  start <- matrix(1L, nrow(query), 1)
  for (n in 5:8) {
    graph <- list(
      idx = matrix(rep(seq_len(n), each = n), n),
      dist = 1 - diag(n)
    )
    g <- graph_knn_query(
      query,
      rbind(z, matrix(rev(x), n - 1, length(x), byrow = TRUE)),
      graph,
      k = 1,
      metric = "correlation",
      init = list(idx = start, dist = start)
    )
    expect_equal(g$idx[1], 1L)
    expect_equal(as.vector(g$dist), c(1, 0, 1))
  }
})

test_that("correlation distances and neighbors survive positive rescaling", {
  reference <- rbind(c(1, -2, 1), c(-1, 0, 1), c(1, 0, -1))
  query <- matrix(c(-1, 0, 1), nrow = 1)
  for (scale in c(1, 1e10, 1e-15)) {
    for (sparse in c(FALSE, TRUE)) {
      ref <- reference * scale
      qry <- query * scale
      if (sparse) {
        ref <- Matrix::sparseMatrix(
          i = row(ref),
          j = col(ref),
          x = c(ref),
          dims = dim(ref)
        )
        qry <- Matrix::sparseMatrix(
          i = row(qry),
          j = col(qry),
          x = c(qry),
          dims = dim(qry)
        )
      }
      info <- paste("scale =", scale, "sparse =", sparse)
      result <- brute_force_knn_query(
        qry,
        ref,
        k = 3,
        metric = "correlation",
        n_threads = 0
      )
      expect_equal(result$idx, matrix(c(2L, 1L, 3L), nrow = 1), info = info)
      expect_equal(
        result$dist,
        matrix(c(0, 1, 2), nrow = 1),
        tolerance = 1e-6,
        info = info
      )
      nearest <- brute_force_knn_query(
        qry,
        ref,
        k = 1,
        metric = "correlation",
        n_threads = 0
      )
      expect_equal(nearest$idx, matrix(2L), info = info)
      expect_equal(nearest$dist, matrix(0), tolerance = 1e-6, info = info)
    }
  }
})

test_that("sparse correlation counts shared features with zero centered products", {
  x <- c(1, 2, 2, 0, 0, 1, 1, 1)
  y <- c(2, 1, 2, 1, 0, 0, 1, 1)
  for (pair in list(
    list(x, y),
    list(y, x),
    list(x, x),
    list(c(1, 2, 0), c(2, 0, 1))
  )) {
    expected <- 1 - stats::cor(pair[[1]], pair[[2]])
    for (obs in c("R", "C")) {
      q <- Matrix::drop0(matrix(pair[[1]], nrow = 1))
      r <- Matrix::drop0(matrix(pair[[2]], nrow = 1))
      if (obs == "C") {
        q <- Matrix::t(q)
        r <- Matrix::t(r)
      }
      for (n_threads in c(0L, 2L)) {
        result <- brute_force_knn_query(
          q,
          r,
          k = 1,
          metric = "correlation",
          obs = obs,
          n_threads = n_threads
        )
        expect_equal_abs(result$dist, matrix(expected), tolerance = 1e-6)
        expect_equal(result$idx, matrix(1L))
      }
    }
  }
})

# correlation-preprocess -------------------------------------------------------

test_that("preprocessed correlation preserves neighbors and distances", {
  res <- brute_force_knn(
    uirism[1:10, ],
    k = 10,
    metric = "correlation-preprocess"
  )
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)

  res <- random_knn(uirism[1:10, ], k = 10, metric = "correlation-preprocess")
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)

  res <- nnd_knn(uirism[1:10, ], k = 10, metric = "correlation-preprocess")
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)

  res <- graph_knn_query(
    reference = uirism[1:10, ],
    query = uirism[1:10, ],
    reference_graph = res,
    k = 10,
    metric = "correlation-preprocess"
  )
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)

  res <- brute_force_knn_query(
    reference = uirism[1:10, ],
    query = uirism[1:10, ],
    k = 10,
    metric = "correlation-preprocess"
  )
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)

  res <- random_knn_query(
    reference = uirism[1:10, ],
    query = uirism[1:10, ],
    k = 10,
    metric = "correlation-preprocess"
  )
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)
  expect_equal(res$idx, cor_index, ignore_attr = "dimnames")
  expect_equal_abs(unname(res$dist), cor_dist, tolerance = 1e-6)
})

test_that("cosine and correlation distances respect both endpoints", {
  x <- rbind(as.matrix(iris[, 1:4]), c(1, 0, 0, 0), c(1, 0.0008, 0, 0))
  n <- nrow(x)
  x <- rbind(x, x, -x)
  rows <- seq_len(n)
  idx <- cbind(rows, rows + n, rows + 2L * n)
  for (data in list(x, Matrix::Matrix(x, sparse = TRUE))) {
    for (metric in c("correlation", "cosine")) {
      d <- knn_distances(data, idx, query = data[rows, ], metric = metric)$dist
      context <- paste(class(data)[1], metric)
      expect_true(all(d[, 1:2] == 0), info = context)
      expect_true(all(d[, 3] >= 2 - 1e-6 & d[, 3] <= 2))
      graph <- brute_force_knn(data, k = 3, metric = metric)
      expect_true(all(graph$dist[rows, 1:2] == 0), info = context)
      expect_gt(graph$dist[n, 3], 0)
    }
  }
})

test_that("overflow in single precision cannot establish an exact match", {
  # The distinct rows both become (Inf, Inf, 0) after scaling and conversion.
  x <- rbind(c(1, 2, 0), c(2, 1, 0))
  idx <- matrix(2:1, nrow = 2)
  expected <- c(cosine = 0.2, correlation = 0.5)
  for (metric in names(expected)) {
    for (data in list(x, Matrix::Matrix(x, sparse = TRUE))) {
      d <- knn_distances(data, idx, metric = metric)$dist
      expect_equal_abs(d, matrix(expected[[metric]], 2), tolerance = 1e-6)
      large <- data * 1e40
      scores <- knn_distances(large, idx, metric = metric)$dist
      expect_true(all(is.na(scores)))
      graph <- brute_force_knn(large, k = 2, metric = metric)
      expect_true(all(graph$idx == 0 & is.na(graph$dist)))
    }

    # Start at the zero row. The four candidates scored together must
    # not displace it with a spurious distance of zero.
    reference <- rbind(c(0, 0, 0), x[rep(2, 4), ])
    graph <- brute_force_knn(reference, k = 5, metric = metric)
    result <- graph_knn_query(
      query = x[1, , drop = FALSE] * 1e40,
      reference = reference * 1e40,
      reference_graph = graph,
      metric = metric,
      init = matrix(1L),
      k = 1
    )
    expect_equal(result$idx[1], 1L)
  }
})

test_that("sparse correlation handles a large constant row with no implicit zeros", {
  x <- rbind(rep(2e19, 4), 1:4)
  sparse <- Matrix::Matrix(x, sparse = TRUE)
  idx <- matrix(c(1, 2, 2, 1), nrow = 2)
  expected <- matrix(c(0, 0, 1, 1), nrow = 2)
  expect_equal(
    knn_distances(sparse, idx, metric = "correlation")$dist,
    expected
  )
  graph <- brute_force_knn(sparse, k = 2, metric = "correlation")
  expect_equal(graph$idx, idx)
  expect_equal(graph$dist, expected)
})

test_that("optimized builders score self and duplicate rows exactly", {
  set.seed(42)
  dqrng::dqset.seed(42)
  # Wide rows expose different accumulation orders for cached norms and
  # blocked dot products. The small rows exercise normalized correlation.
  fixtures <- list(
    cosine = matrix(rnorm(32 * 1024), 32),
    correlation = as.matrix(unique(iris[, 1:4]))[1:32, ]
  )
  for (metric in names(fixtures)) {
    x <- fixtures[[metric]]
    z <- rbind(x, x)
    ids <- rep(seq_len(nrow(x)), 2)
    graphs <- list(
      rpf_knn(z, k = 6, metric = metric, n_trees = 1, leaf_size = nrow(z)),
      rnnd_knn(z, k = 6, metric = metric, n_threads = 2),
      nnd_knn(z, k = 6, metric = metric)
    )
    for (g in graphs) {
      # Test the distances for the IDs found, independently of search recall.
      same <- ids[g$idx] == ids
      expect_true(any(same & g$idx != row(g$idx)))
      expect_true(all(g$dist[same] == 0), info = metric)
      expect_true(all(g$dist >= 0 & g$dist <= 2))
    }
  }
})

test_that("batched angular queries find exact copies beyond the initial neighbors", {
  set.seed(451)
  dqrng::dqset.seed(451)
  x <- matrix(rnorm(17 * 65), nrow = 17)
  query <- x[1:8, ]
  # All rows are connected. Start away from the matches so the query
  # kernel must score them while expanding a neighbor list.
  init <- matrix(13:17, nrow(query), 5, byrow = TRUE)
  for (metric in c("cosine", "correlation")) {
    index <- rnnd_build(
      x,
      k = nrow(x),
      metric = metric,
      diversify_prob = 0,
      pruning_degree_multiplier = NULL
    )
    for (g in list(
      rnnd_query(index, query, k = 5, init = init),
      rnnd_query(rnnd_prepare(index), query, k = 5)
    )) {
      expect_equal(g$idx[, 1], seq_len(nrow(query)))
      expect_true(all(g$dist[, 1] == 0))
    }
  }
})
