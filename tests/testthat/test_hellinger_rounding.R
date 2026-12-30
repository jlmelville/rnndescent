for (sparse in c(FALSE, TRUE)) {
  for (obs in c("R", "C")) {
    test_that(paste("plain Hellinger keeps near counterparts", sparse, obs), {
      reference <- matrix((seq_len(200) * 0.013) %% 1, 20, 10)
      query <- reference + 1e-6
      if (obs == "C") {
        reference <- t(reference)
        query <- t(query)
      }
      if (sparse) {
        reference <- Matrix::Matrix(reference, sparse = TRUE)
        query <- Matrix::Matrix(query, sparse = TRUE)
      }
      plain <- brute_force_knn_query(
        query,
        reference,
        k = 1,
        metric = "hellinger",
        use_alt_metric = FALSE,
        obs = obs
      )
      expect_identical(as.integer(plain$idx), seq_len(20))
      expect_true(all(is.finite(plain$dist)))
      # Float arithmetic still limits tiny-distance accuracy; keep the neighbors.
      expect_true(all(plain$dist < 1e-3))

      default <- brute_force_knn_query(
        query,
        reference,
        k = 1,
        metric = "hellinger",
        obs = obs
      )
      expect_identical(as.integer(default$idx), seq_len(20))
      for (use_alt_metric in c(FALSE, TRUE)) {
        self <- brute_force_knn_query(
          reference,
          reference,
          k = 1,
          metric = "hellinger",
          use_alt_metric = use_alt_metric,
          obs = obs
        )
        expect_identical(as.integer(self$idx), seq_len(20))
      }
      built <- brute_force_knn(
        reference,
        k = 1,
        metric = "hellinger",
        use_alt_metric = FALSE,
        obs = obs
      )
      expect_identical(as.integer(built$idx), seq_len(20))
    })
  }

  test_that(
    paste("plain Hellinger retains finite and zero distances", sparse),
    {
      data <- rbind(c(1, 0), c(0, 1), c(1, 1), c(0, 0))
      # Independent square-root definition, with package zero conventions.
      oracle <- outer(
        seq_len(4),
        seq_len(4),
        Vectorize(function(i, j) {
          x <- data[i, ]
          y <- data[j, ]
          sx <- sum(x)
          sy <- sum(y)
          if (sx == 0 || sy == 0) {
            return(if (sx == sy) 0 else 1)
          }
          sqrt(sum((sqrt(x / sx) - sqrt(y / sy))^2) / 2)
        })
      )
      input <- if (sparse) Matrix::Matrix(data, sparse = TRUE) else data
      nn <- brute_force_knn_query(
        input,
        input,
        k = 4,
        metric = "hellinger",
        use_alt_metric = FALSE
      )
      selected <- matrix(
        oracle[cbind(rep(seq_len(4), 4), as.vector(nn$idx))],
        4
      )
      expect_equal_abs(nn$dist, selected, tolerance = 1e-6)
    }
  )

  test_that(paste("Hellinger keeps the closest match across scales", sparse), {
    # At 2^-61 the product of the row sums is normal, but squaring the
    # second weight rounds to zero in single precision.
    x <- rbind(c(1, 0), c(1, 2^-14), c(0, 1), c(0, 0))
    if (sparse) {
      x <- Matrix::Matrix(x, sparse = TRUE)
    }
    for (scale in c(1e-25, 2^-61, 1, 1e25)) {
      data <- x * scale
      for (alt in c(FALSE, TRUE)) {
        nn <- brute_force_knn_query(
          data[c(2, 4), ],
          data,
          k = 4,
          metric = "hellinger",
          use_alt_metric = alt
        )
        expect_identical(nn$idx[, 1], c(2L, 4L))
        expect_equal(nn$dist[, 1], c(0, 0))
        expect_equal(nn$dist[, 4], c(1, 1))
      }
    }
  })
}

test_that("Hellinger distinguishes exact matches from similar distributions", {
  pairs <- list(
    rbind(c(1, 2^-24), c(2, 0.75 * 2^-23)),
    rbind(c(43, 44), c(44, 45)),
    rbind(c(1, 0), c(1, 2^-55))
  )
  for (pair in pairs) {
    roots <- sqrt(pair / rowSums(pair))
    h <- sqrt(sum((roots[1, ] - roots[2, ])^2) / 2)
    for (input in list(identity, function(x) methods::as(x, "dgCMatrix"))) {
      q <- input(pair[1, , drop = FALSE])
      x <- input(pair)
      for (alt in c(FALSE, TRUE)) {
        self <- brute_force_knn(
          x,
          k = 2,
          metric = "hellinger",
          use_alt_metric = alt
        )
        expect_equal(self$idx[, 1], 1:2)
        expect_equal(self$dist[, 2] / h, c(1, 1), tolerance = 1e-6)
        for (order in list(1:2, 2:1)) {
          g <- brute_force_knn_query(
            q,
            x[order, ],
            k = 1,
            metric = "hellinger",
            use_alt_metric = alt
          )
          expect_equal(order[g$idx[1]], 1L)
          expect_equal(g$dist[1], 0)
        }
      }
      index <- rnnd_build(x, k = 2, metric = "hellinger", n_trees = 1)
      for (g in list(
        rnnd_query(index, q, k = 2),
        rnnd_query(rnnd_prepare(index), q, k = 2)
      )) {
        expect_equal(as.vector(g$idx), 1:2)
        expect_equal(g$dist[1], 0)
        expect_equal(g$dist[2] / h, 1, tolerance = 1e-6)
      }
    }
  }
})

test_that("Hellinger keeps proportional counts tied at zero", {
  x <- rbind(c(1, 2, 3), c(3, 6, 9), c(1, 2, 3 + 2^-19))
  for (data in list(x, Matrix::drop0(x))) {
    g <- brute_force_knn(data, k = 3, metric = "hellinger")
    expect_setequal(g$idx[1, 1:2], 1:2)
    expect_equal(g$dist[1, 1:2], c(0, 0))
    expect_gt(g$dist[1, 3], 0)
  }
})

test_that("a wide Hellinger leaf keeps both copies in either feature order", {
  a <- c(rep(1, 8), rep(2^-25, 29992))
  b <- c(rep(1, 8), rep(2^-24, 29992))
  for (alt in c(FALSE, TRUE)) {
    for (x in list(rbind(a, a, b), rbind(rev(a), rev(a), rev(b)))) {
      g <- rnnd_knn(
        x,
        k = 2,
        metric = "hellinger",
        n_trees = 1,
        leaf_size = 3,
        use_alt_metric = alt
      )
      expect_setequal(g$idx[1, ], 1:2)
      expect_equal(g$dist[1, ], c(0, 0))
    }
  }
})

test_that("Hellinger traversal compares a close batch with an exact match", {
  a <- c(43, 44)
  b <- c(44, 45)
  for (n in 5:8) {
    # The match is last, either in the batch or in the scalar remainder.
    data <- rbind(c(0, 0), matrix(b, n - 2, 2, byrow = TRUE), a)
    graph <- list(
      idx = matrix(rep(seq_len(n), each = n), n),
      dist = 1 - diag(n)
    )
    for (alt in c(FALSE, TRUE)) {
      g <- graph_knn_query(
        rbind(a),
        data,
        graph,
        k = 1,
        metric = "hellinger",
        init = list(idx = matrix(1L), dist = matrix(1)),
        use_alt_metric = alt
      )
      expect_equal(g$idx[1], n)
      expect_equal(g$dist[1], 0)
    }
  }
})

test_that("Hellinger traversal finds matches across a mixed-scale batch", {
  # Starting at 1 exposes four candidates together and one final candidate.
  data <- diag(6) * 2^c(0, -80, 80, 0, -80, 80)
  graph <- list(idx = matrix(rep(1:6, each = 6), 6), dist = 1 - diag(6))
  start <- list(idx = matrix(1L, 5), dist = matrix(1, 5))
  for (alt in c(FALSE, TRUE)) {
    nn <- graph_knn_query(
      data[2:6, ],
      data,
      graph,
      k = 1,
      metric = "hellinger",
      init = start,
      use_alt_metric = alt
    )
    expect_identical(nn$idx[, 1], 2:6)
    expect_equal(nn$dist[, 1], rep(0, 5))
  }
})
