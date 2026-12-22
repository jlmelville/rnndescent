library(rnndescent)

test_that("dense Euclidean leaf distances include trailing features", {
  set.seed(951)
  for (width in c(7L, 8L, 9L, 19L)) {
    x <- matrix(rnorm(11L * width), ncol = width)
    graph <- rpf_knn(x, k = 11L, n_trees = 1L, leaf_size = 11L, n_threads = 2L)
    expected <- unname(t(apply(as.matrix(dist(x)), 1L, sort)))
    expect_equal(graph$dist, expected, tolerance = 1e-6)
    expect_equal(knn_distances(x, graph$idx)$dist, expected, tolerance = 1e-6)
  }
})

test_that("Bray-Curtis", {
  dbf <- brute_force_knn(ui10z, k = 4, metric = "braycurtis")
  sbd <- brute_force_knn(ui10sp, k = 4, metric = "braycurtis")
  expect_equal(dbf, sbd, tolerance = 1e-7)
})

test_that("Canberra", {
  dbf <- brute_force_knn(ui10z, k = 4, metric = "canberra")
  sbd <- brute_force_knn(ui10sp, k = 4, metric = "canberra")
  expect_equal(dbf, sbd)
})

test_that("Chebyshev", {
  dbf <- brute_force_knn(ui10z, k = 4, metric = "chebyshev")
  sbd <- brute_force_knn(ui10sp, k = 4, metric = "chebyshev")
  expect_equal(dbf, sbd)
})

test_that("Cosine", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "cosine")
  araw <- brute_force_knn(bitdata, k = 4, metric = "alternative-cosine")
  expect_equal(1 - 2^-araw$dist, bfdense$dist, tolerance = 1e-7)
  expect_equal(
    brute_force_knn(bitdata, k = 4, metric = "cosine", use_alt_metric = FALSE),
    bfdense,
    tolerance = 1e-7
  )

  # sparse
  bfsparse <- brute_force_knn(
    bitdatasp,
    k = 4,
    metric = "cosine",
    use_alt_metric = FALSE
  )
  # The plain dense and sparse kernels can differ by a float rounding unit.
  expect_equal(bfdense, bfsparse, tolerance = 1e-6)

  # check sparse uncorrection
  set.seed(1337)
  spunc <- nnd_knn(
    bitdatasp,
    k = 4,
    metric = "cosine",
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "cosine")
  )
  set.seed(1337)
  spnoc <- nnd_knn(
    bitdatasp,
    k = 4,
    metric = "cosine",
    use_alt_metric = FALSE,
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "cosine")
  )
  expect_equal(spunc, spnoc, tolerance = 1e-7)
})

test_that("Dice", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "dice")
  bfbin <- brute_force_knn(lbitdata, k = 4, metric = "dice")

  expect_equal(bfdense, bfbin)

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "dice")
  expect_equal(bfdense, bfsparse)
})

test_that("Dot", {
  bfdense <- brute_force_knn(ui10z, k = 4, metric = "dot")
  bfsparse <- brute_force_knn(ui10sp, k = 4, metric = "dot")
  expect_equal(bfdense, bfsparse, tolerance = 1e-3)

  bfdense <- brute_force_knn(bitdata, k = 4, metric = "dot")
  araw <- brute_force_knn(bitdata, k = 4, metric = "alternative-dot")
  unc <- apply_alt_metric_uncorrection("dot", bfdense$dist)
  expect_equal(unc, araw$dist)
  expect_equal(
    brute_force_knn(bitdata, k = 4, metric = "dot", use_alt_metric = FALSE),
    bfdense,
    tolerance = 1e-7
  )

  # check dense uncorrection
  set.seed(1337)
  dunc <- nnd_knn(
    bitdata,
    k = 4,
    metric = "dot",
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "dot")
  )
  set.seed(1337)
  dnoc <- nnd_knn(
    bitdata,
    k = 4,
    metric = "dot",
    use_alt_metric = FALSE,
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "dot")
  )
  expect_equal(dunc, dnoc, tolerance = 1e-7)

  # sparse
  bfsparse <- brute_force_knn(
    bitdatasp,
    k = 4,
    metric = "dot",
    use_alt_metric = FALSE
  )
  expect_equal(bfdense, bfsparse, tolerance = 1e-6)
  bfsparsec <- brute_force_knn(bitdatasp, k = 4, metric = "dot")
  expect_equal(bfdense, bfsparsec, tolerance = 1e-5)

  # check sparse uncorrection
  set.seed(1337)
  spunc <- nnd_knn(
    bitdatasp,
    k = 4,
    metric = "dot",
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "dot")
  )
  set.seed(1337)
  spnoc <- nnd_knn(
    bitdatasp,
    k = 4,
    metric = "dot",
    use_alt_metric = FALSE,
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "dot")
  )
  expect_equal(spunc, spnoc, tolerance = 1e-7)

  # query
  bfsparse_query <- brute_force_knn_query(
    bitdatasp,
    bitdatasp,
    k = 4,
    metric = "dot",
    use_alt_metric = FALSE
  )
})

test_that("Hamming", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "hamming")
  bfbin <- brute_force_knn(lbitdata, k = 4, metric = "hamming")
  expect_equal(bfdense, bfbin)

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "hamming")
  expect_equal(bfdense, bfsparse)
})

test_that("Haversine", {
  # fmt: skip
  coords_rad <- matrix(c(
        0.0,  0.0,
        0.01047198,  0.00436332,
       -0.01570796, -0.00523599,
        0.03141593,  0.00698132,
       -0.04363323, -0.0122173,
        0.17453293,  3.12413936,
        0.18151424, -3.13286601,
        0.16929694,  3.11192206,
        1.55334303,  0.0       ,
        1.54636172,  1.57079633
    ), byrow = TRUE, nrow = 10, ncol = 2)

  # data validated against sklearn haversine distances
  # fmt: skip
  expected_idx <- matrix(c(
        1,  2,  3,  4,  5, 9,
        2,  1,  4,  3,  5, 9,
        3,  1,  2,  5,  4, 9,
        4,  2,  1,  3,  5, 9,
        5,  3,  1,  2,  4, 9,
        6,  8,  7, 10,  9, 4,
        7,  6,  8, 10,  9, 4,
        8,  6,  7, 10,  9, 4,
        9, 10,  7,  6,  8, 4,
        10,  9,  7,  6,  8, 4), byrow = TRUE, nrow = 10, ncol = 6)

  # fmt: skip
  expected_dist <- matrix(c(
        0.0, 0.01134461, 0.01655758, 0.03218203, 0.04531034, 1.55334303,
        0.0, 0.01134461, 0.02110686, 0.02788423, 0.05658752, 1.54287122,
        0.0, 0.01655758, 0.02788423, 0.02878391, 0.04868148, 1.56905124,
        0.0, 0.02110686, 0.03218203, 0.04868148, 0.07746468, 1.52192753,
        0.0, 0.02878391, 0.04531034, 0.05658752, 0.07746468, 1.59697757,
        0.0, 0.01312667, 0.02669514, 1.39588962, 1.41371404, 2.93421186,
        0.0, 0.02669514, 0.03973271, 1.38955007, 1.40673471, 2.92865540,
        0.0, 0.01312667, 0.03973271, 1.40082556, 1.41894502, 2.93758754,
        0.0, 0.03002677, 1.40673471, 1.41371404, 1.41894502, 1.52192753,
        0.0, 0.03002677, 1.38955007, 1.39588962, 1.40082556, 1.53921921),
        byrow = TRUE, nrow = 10, ncol = 6)

  bf <- brute_force_knn(coords_rad, k = 6, metric = "haversine")

  expect_equal(bf$idx, expected_idx)
  expect_equal(bf$dist, expected_dist, tolerance = 1e-6)

  # probably a big risk of users passing data in degrees so check and error
  # fmt: skip
  coords_deg <- matrix(c(
        0.0,     0.00,
        0.6,     0.25,
       -0.9,    -0.30,
        1.8,     0.40,
       -2.5,    -0.70,
        10.0,  179.00,
        10.4, -179.50,
        9.7,   178.30,
        89.0,    0.00,
        88.6,   90.00
    ), byrow = TRUE, nrow = 10, ncol = 2)

  expect_error(
    brute_force_knn(coords_deg, k = 6, metric = "haversine"),
    "haversine expects radians"
  )

  bad <- matrix(runif(9), ncol = 3)
  expect_error(
    brute_force_knn(bad, k = 3, metric = "haversine"),
    "haversine is only defined for 2 dimensional data"
  )
})

test_that("shared dense graph queries agree with exhaustive scalar distances", {
  reference <- rbind(
    c(-3, 1, 0, 0),
    c(0, 2, -1, 1),
    c(1, -1, 0, 2),
    c(1, -2, 3, 0),
    c(-1, 2, -3, 0),
    c(0, 0, 0, 0),
    c(1, 1, 1, 1),
    c(0, 0, 1, 2)
  )
  query <- rbind(c(1, -2, 3, 0), c(0, 0, 0, 0))
  # The first seed exposes a full batch of four candidates and a scalar tail.
  graph <- Matrix::sparseMatrix(
    i = 4:8,
    j = rep(1L, 5),
    x = 1,
    dims = c(8L, 8L)
  )
  init <- matrix(rep(1:3, each = nrow(query)), nrow(query))
  for (metric in c(
    "braycurtis",
    "canberra",
    "chebyshev",
    "manhattan",
    "cosine",
    "alternative-cosine",
    "correlation",
    "hellinger"
  )) {
    ref <- if (metric == "hellinger") abs(reference) else reference
    qry <- if (metric == "hellinger") abs(query) else query
    for (alt in if (metric == "hellinger") c(FALSE, TRUE) else FALSE) {
      result <- graph_knn_query(
        qry,
        ref,
        graph,
        k = 3L,
        init = init,
        metric = metric,
        use_alt_metric = alt
      )
      exact <- brute_force_knn_query(
        qry,
        ref,
        k = 3L,
        metric = metric,
        use_alt_metric = alt
      )
      expect_equal(result$dist, exact$dist, tolerance = 2e-6)
      expect_equal(
        result$dist,
        knn_distances(ref, result$idx, metric = metric, query = qry)$dist,
        tolerance = 2e-6
      )
    }
  }
})

test_that("Hellinger", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "hellinger")
  araw <- brute_force_knn(bitdata, k = 4, metric = "alternative-hellinger")
  unc <- apply_alt_metric_uncorrection("hellinger", bfdense$dist)
  expect_equal(unc, araw$dist)
  expect_equal(
    brute_force_knn(
      bitdata,
      k = 4,
      metric = "hellinger",
      use_alt_metric = FALSE
    ),
    bfdense,
    tolerance = 1e-7
  )

  # check dense uncorrection
  set.seed(1337)
  dunc <- nnd_knn(
    bitdata,
    k = 4,
    metric = "hellinger",
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "hellinger")
  )
  set.seed(1337)
  dnoc <- nnd_knn(
    bitdata,
    k = 4,
    metric = "hellinger",
    use_alt_metric = FALSE,
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "hellinger")
  )
  expect_equal(dunc, dnoc, tolerance = 1e-7)

  # sparse
  bfsparse <- brute_force_knn(
    bitdatasp,
    k = 4,
    metric = "hellinger",
    use_alt_metric = FALSE
  )
  expect_equal(bfdense, bfsparse, tolerance = 1e-7)
  bfsparsec <- brute_force_knn(bitdatasp, k = 4, metric = "hellinger")
  expect_equal(bfdense, bfsparsec, tolerance = 1e-7)

  # check sparse uncorrection
  set.seed(1337)
  spunc <- nnd_knn(
    bitdatasp,
    k = 4,
    metric = "hellinger",
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "hellinger")
  )
  set.seed(1337)
  spnoc <- nnd_knn(
    bitdatasp,
    k = 4,
    metric = "hellinger",
    use_alt_metric = FALSE,
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "hellinger")
  )
  expect_equal(spunc, spnoc, tolerance = 1e-7)
})

test_that("Jaccard", {
  # check corrections
  jbf <- brute_force_knn(bitdata, k = 4, metric = "jaccard")
  aj_raw <- brute_force_knn(bitdata, k = 4, metric = "alternative-jaccard")
  j_unc <- apply_alt_metric_uncorrection("jaccard", jbf$dist)
  expect_equal(j_unc, aj_raw$dist)

  expect_equal(
    brute_force_knn(bitdata, k = 4, metric = "jaccard", use_alt_metric = FALSE),
    jbf,
    tolerance = 1e-7
  )
  expect_equal(
    jbf,
    brute_force_knn(lbitdata, k = 4, metric = "jaccard"),
    tolerance = 1e-7
  )

  bfbin <- brute_force_knn(lbitdata, k = 4, metric = "jaccard")
  expect_identical(
    bfbin,
    brute_force_knn(lbitdata, k = 4, metric = "jaccard", use_alt_metric = FALSE)
  )

  # check dense uncorrection
  set.seed(1337)
  dunc <- nnd_knn(
    bitdata,
    k = 4,
    metric = "jaccard",
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "jaccard")
  )
  set.seed(1337)
  dnoc <- nnd_knn(
    bitdata,
    k = 4,
    metric = "jaccard",
    use_alt_metric = FALSE,
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "jaccard")
  )
  expect_equal(dunc, dnoc, tolerance = 1e-7)

  # check sparse
  bfsparse <- brute_force_knn(
    bitdatasp,
    k = 4,
    metric = "jaccard",
    use_alt_metric = FALSE
  )
  expect_equal(bfsparse, jbf, tolerance = 1e-7)

  # check sparse uncorrection
  set.seed(1337)
  spunc <- nnd_knn(
    bitdatasp,
    k = 4,
    metric = "jaccard",
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "jaccard")
  )
  set.seed(1337)
  spnoc <- nnd_knn(
    bitdatasp,
    k = 4,
    metric = "jaccard",
    use_alt_metric = FALSE,
    n_iters = 0,
    init = random_knn(bitdatasp, k = 4, metric = "jaccard")
  )
  expect_equal(spunc, spnoc, tolerance = 1e-7)
})

test_that("default logical Jaccard handles partial and full packed words", {
  for (width in c(63L, 64L, 65L)) {
    reference <- matrix(FALSE, width, 5L)
    reference[c(1L, width), 2L] <- TRUE
    reference[1L, 3L] <- TRUE
    reference[width, 4L] <- TRUE
    reference[2L, 5L] <- TRUE
    query <- reference[, c(1L, 2L, 5L)]
    logical_result <- brute_force_knn_query(
      query,
      reference,
      k = 5L,
      metric = "jaccard",
      obs = "C"
    )
    numeric_result <- brute_force_knn_query(
      query * 1,
      reference * 1,
      k = 5L,
      metric = "jaccard",
      obs = "C"
    )
    expect_identical(logical_result, numeric_result)
    expect_identical(
      brute_force_knn(reference, k = 5L, metric = "jaccard", obs = "C"),
      brute_force_knn(reference * 1, k = 5L, metric = "jaccard", obs = "C")
    )
  }
})

test_that("Jensen-Shannon", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "jensenshannon")

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "jensenshannon")
  expect_equal(bfdense, bfsparse)
})

test_that("Matching", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "matching")
  bfbin <- brute_force_knn(lbitdata, k = 4, metric = "matching")

  expect_equal(bfdense, bfbin)

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "matching")
  expect_equal(bfdense, bfsparse)
})

test_that("Kulsinski", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "kulsinski")
  bfbin <- brute_force_knn(lbitdata, k = 4, metric = "kulsinski")
  expect_equal(bfdense, bfbin)

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "kulsinski")
  expect_equal(bfdense, bfsparse)
})

test_that("Rogers-Tanimoto", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "rogerstanimoto")
  bfbin <- brute_force_knn(lbitdata, k = 4, metric = "rogerstanimoto")

  expect_equal(bfdense, bfbin)

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "rogerstanimoto")
  expect_equal(bfdense, bfsparse)
})

test_that("Russell-Rao", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "russellrao")
  bfbin <- brute_force_knn(lbitdata, k = 4, metric = "russellrao")

  expect_equal(bfdense, bfbin)

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "russellrao")
  expect_equal(bfdense, bfsparse)
})

test_that("Sokal-Michener", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "sokalmichener")
  bfbin <- brute_force_knn(lbitdata, k = 4, metric = "sokalmichener")

  expect_equal(bfdense, bfbin)

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "sokalmichener")
  expect_equal(bfdense, bfsparse)
})

test_that("Sokal-Sneath", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "sokalsneath")
  bfbin <- brute_force_knn(lbitdata, k = 4, metric = "sokalsneath")

  expect_equal(bfdense, bfbin)

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "sokalsneath")
  expect_equal(bfdense, bfsparse)
})

test_that("Spearman Rank", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "spearmanr")

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "spearmanr")
  expect_equal(bfdense, bfsparse, tolerance = 1e-6)

  # test with negative values
  set.seed(42)
  m <- matrix(rnorm(10 * 10), nrow = 10)
  mz <- m
  mz[sample(length(m), 20)] <- 0
  msp <- Matrix::drop0(mz)
  expect_equal(
    brute_force_knn(mz, metric = "spearmanr", k = 4),
    brute_force_knn(msp, metric = "spearmanr", k = 4),
    tolerance = 1e-6
  )
})

test_that("Spearman searches retain constant rows and their neighbors", {
  x <- rbind(
    c(0, 0, 0, 0, 0),
    c(2, 2, 2, 2, 2),
    c(-1, 0, 0, 2, 0),
    c(1, 3, 0, 0, 0)
  )
  # The two varying rows have rank correlation -1/2 after averaging ties.
  expected <- rbind(
    c(0, 0, 1, 1),
    c(0, 0, 1, 1),
    c(1, 1, 0, 1.5),
    c(1, 1, 1.5, 0)
  )
  for (data in list(x, Matrix::drop0(x))) {
    for (threads in c(0L, 2L)) {
      graphs <- list(
        brute_force_knn(data, k = 4, metric = "spearmanr", n_threads = threads),
        brute_force_knn_query(
          data,
          data,
          k = 4,
          metric = "spearmanr",
          n_threads = threads
        )
      )
      for (graph in graphs) {
        for (i in 1:4) {
          ids <- graph$idx[i, ]
          expect_equal(sort(ids), 1:4)
          expect_equal(
            graph$dist[i, order(ids)],
            expected[i, ],
            tolerance = 1e-6
          )
        }
      }
    }
  }
})

test_that("wide constant rows keep exact Spearman distances", {
  # Averaging 6002 tied ranks in single precision can give a nonzero variance.
  n <- 6002L
  x <- rbind(numeric(n), rep(2, n), c(-1, 2, numeric(n - 2)))
  idx <- matrix(rep(1:3, each = 3), nrow = 3)
  expected <- rbind(c(0, 0, 1), c(0, 0, 1), c(1, 1, 0))
  for (data in list(x, Matrix::drop0(x))) {
    distances <- knn_distances(data, idx, metric = "spearmanr")
    expect_equal(distances$dist, expected, tolerance = 0)
  }

  set.seed(125)
  index <- rnnd_build(
    x,
    k = 3,
    metric = "spearmanr",
    n_trees = 1,
    leaf_size = 3,
    n_iters = 0
  )
  graphs <- list(
    brute_force_knn(x, k = 3, metric = "spearmanr"),
    brute_force_knn_query(x, x, k = 3, metric = "spearmanr"),
    rnnd_query(index, x, k = 3),
    rnnd_query(rnnd_prepare(index), x, k = 3)
  )
  for (graph in graphs) {
    for (i in 1:3) {
      ids <- graph$idx[i, ]
      expect_equal(sort(ids), 1:3)
      expect_equal(graph$dist[i, order(ids)], expected[i, ], tolerance = 0)
    }
  }
})

test_that("cached Spearman queries preserve tied ranks and constant vectors", {
  set.seed(94L)
  reference <- matrix(sample(-4:4, 33L * 64L, replace = TRUE), 33L, 64L)
  reference[, 1L] <- 0
  reference[, 2L] <- 1
  query <- cbind(reference[, 1:6], -reference[, 7:10])

  for (margin in c("explicit", "implicit")) {
    index <- rnnd_build(
      reference,
      k = 8L,
      metric = "spearmanr",
      margin = margin,
      n_trees = 3L,
      n_iters = 2L,
      obs = "C"
    )
    for (threads in c(0L, 8L)) {
      result <- rnnd_query(index, query, k = 4L, obs = "C", n_threads = threads)
      expected <- matrix(0, ncol(query), 4L)
      for (i in seq_len(ncol(query))) {
        y <- query[, i]
        for (j in seq_len(ncol(expected))) {
          x <- reference[, result$idx[i, j]]
          constant_x <- length(unique(x)) == 1L
          constant_y <- length(unique(y)) == 1L
          expected[i, j] <- if (constant_x || constant_y) {
            as.numeric(constant_x != constant_y)
          } else {
            1 - stats::cor(x, y, method = "spearman")
          }
        }
      }
      expect_equal(result$dist, expected, tolerance = 1e-6)
    }
  }
})

test_that("Symmetric KL", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "symmetrickl")

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "symmetrickl")
  expect_equal(bfdense, bfsparse)
})

test_that("trueangular returns normalized signed angles and zero conventions", {
  # Reference directions are 0, 60, 90, 120 and 180 degrees, then zero.
  reference <- rbind(
    c(1, 0),
    c(1, sqrt(3)),
    c(0, 1),
    c(-1, sqrt(3)),
    c(-1, 0),
    c(0, 0)
  )
  query <- rbind(c(1, 0), c(0, 0))
  expected <- rbind(
    c(0, 1 / 3, 1 / 2, 2 / 3, 1, 1 / 2),
    c(1 / 2, 1 / 2, 1 / 2, 1 / 2, 1 / 2, 0)
  )
  stored_zeros <- function(x) {
    Matrix::sparseMatrix(
      i = rep(seq_len(nrow(x)), ncol(x)),
      j = rep(seq_len(ncol(x)), each = nrow(x)),
      x = as.vector(x),
      dims = dim(x)
    )
  }
  as_sparse <- function(x) methods::as(Matrix::drop0(x), "generalMatrix")
  for (convert in list(identity, as_sparse, stored_zeros)) {
    for (use_alt in c(TRUE, FALSE)) {
      result <- brute_force_knn_query(
        convert(query),
        convert(reference),
        k = 6,
        metric = "trueangular",
        use_alt_metric = use_alt
      )
      for (i in seq_len(nrow(query))) {
        expect_equal(sort(result$idx[i, ]), 1:6)
        expect_equal(
          result$dist[i, order(result$idx[i, ])],
          expected[i, ],
          tolerance = 1e-6
        )
        expect_true(all(diff(result$dist[i, ]) >= 0))
      }
    }
  }
})

test_that("trueangular selects nearer acute and nonpositive directions", {
  query <- matrix(c(1, 0), nrow = 1)
  for (reference in list(
    rbind(c(1, sqrt(3)), c(1, 0)),
    rbind(c(-1, 0), c(-1, sqrt(3)), c(0, 1))
  )) {
    expected <- if (nrow(reference) == 2) 0 else 1 / 2
    for (use_alt in c(TRUE, FALSE)) {
      result <- brute_force_knn_query(
        query,
        reference,
        k = 1,
        metric = "trueangular",
        use_alt_metric = use_alt
      )
      expect_equal(result$idx, matrix(nrow(reference)))
      expect_equal(result$dist, matrix(expected), tolerance = 1e-6)
    }
  }
})

test_that("trueangular preserves supplied initial angular distances", {
  data <- rbind(c(1, 0), c(1, sqrt(3)), c(-1, 0), c(0, 0))
  # fmt: skip
  distances <- matrix(c(
    0,     1 / 3, 1,     1 / 2,
    1 / 3, 0,     2 / 3, 1 / 2,
    1,     2 / 3, 0,     1 / 2,
    1 / 2, 1 / 2, 1 / 2, 0
  ), nrow = 4, byrow = TRUE)
  init <- list(
    idx = matrix(rep(1:4, 4), nrow = 4, byrow = TRUE),
    dist = distances
  )
  for (input in list(data, Matrix::drop0(data))) {
    for (use_alt in c(TRUE, FALSE)) {
      result <- nnd_knn(
        input,
        k = 4,
        init = init,
        n_iters = 0,
        progress = "dist",
        metric = "trueangular",
        use_alt_metric = use_alt
      )
      for (i in 1:4) {
        expect_equal(sort(result$idx[i, ]), 1:4)
        expect_equal(
          result$dist[i, order(result$idx[i, ])],
          distances[i, ],
          tolerance = 1e-6
        )
      }
    }
  }
})

test_that("trueangular refines initial graphs with missing entries", {
  set.seed(42)
  true_nnd <-
    nnd_knn(
      bitdata,
      k = 4,
      init = random_knn(bitdata, k = 4, metric = "trueangular"),
      metric = "trueangular",
      progress = "dist",
      max_candidates = 8
    )
  true_bf <- brute_force_knn(bitdata, k = 4, metric = "trueangular")
  expect_equal(true_nnd, true_bf)
  set.seed(42)
  spinit <- random_knn(bitdatasp, k = 4, metric = "trueangular")
  spinit$idx[1, 2] <- 0
  spinit$dist[1, 2] <- NA
  true_nnd <-
    nnd_knn(
      bitdatasp,
      k = 4,
      init = spinit,
      metric = "trueangular",
      progress = "dist",
      max_candidates = 8
    )
  expect_equal(true_nnd, true_bf, tolerance = 1e-4)
})

test_that("TS-SS", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "tsss")
  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "tsss")
  expect_equal(bfdense, bfsparse)

  #8: TS-SS distances seem to be off by a factor of 2 compared to the definiton
  # in the paper. rnndescent was designed to reproduce the PyNNDescent results
  # which we will test against below and divide by 2
  # fmt: skip
  python_distances <-
    matrix(c(0, 0.29106654, 1.50010305, 1.76843838,
           0, 0.20153333, 0.34656114, 0.369184,
           0, 0.09994711, 0.27364606, 0.49758044,
           0, 0.15930582, 0.44352352, 0.78938532,
           0, 0.06631046, 0.19698709, 0.27364606,
           0, 0.29106654, 0.75232326, 1.30880218,
           0, 0.09994711, 0.19698709, 0.20153333,
           0, 0.06631046, 0.34656114, 0.44352352,
           0, 0.15930582, 0.9577528, 1.0852265,
           0, 1.30880218, 1.50010305, 5.27228563),
         nrow = 10, ncol = 4, byrow = TRUE) / 2
  ui10_tsss <- brute_force_knn(ui10, k = 4, metric = "tsss")
  expect_equal(ui10_tsss$dist, python_distances, tolerance = 1e-4)
})

test_that("Yule", {
  bfdense <- brute_force_knn(bitdata, k = 4, metric = "yule")
  bfbin <- brute_force_knn(lbitdata, k = 4, metric = "yule")

  expect_equal(bfdense, bfbin)

  bfsparse <- brute_force_knn(bitdatasp, k = 4, metric = "yule")
  expect_equal(bfdense, bfsparse)
})
