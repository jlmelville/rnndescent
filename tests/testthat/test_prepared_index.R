test_that("prepared dense Euclidean queries preserve results and RNG state", {
  data <- matrix(c(0:63, (0:63)^2 %% 17), ncol = 2)
  query <- data[seq(1, 57, by = 4), , drop = FALSE]
  run <- function(index, query, threads, epsilon, fraction) {
    set.seed(291L)
    dqrng::dqset.seed(291L)
    result <- rnnd_query(
      index,
      query,
      k = 8L,
      epsilon = epsilon,
      max_search_fraction = fraction,
      n_threads = threads
    )
    list(result = result, rng = .Random.seed, dq = dq_checkpoint())
  }
  # Prepared indexes also accept integer flags stored in ordinary indexes.
  for (use_alt_metric in c(1L, 0L)) {
    set.seed(739L)
    index <- rnnd_build(
      data,
      k = 8L,
      n_trees = 2L,
      leaf_size = 4L,
      n_iters = 1L,
      use_alt_metric = use_alt_metric,
      n_search_trees = if (use_alt_metric) 1L else 2L
    )
    before <- list(.Random.seed, dq_checkpoint(before_seed = 739L))
    prepared <- rnnd_prepare(index)
    expect_identical(list(.Random.seed, dq_checkpoint()), before)
    expect_s3_class(prepared, "rnndescent_prepared_index")
    for (threads in c(0L, 2L)) {
      for (fraction in c(0, 5 / nrow(data), 1)) {
        expect_identical(
          run(prepared, query, threads, 0.2, fraction),
          run(index, query, threads, 0.2, fraction)
        )
      }
      empty <- query[integer(), , drop = FALSE]
      expect_identical(
        run(prepared, empty, threads, 0.1, 1),
        run(index, empty, threads, 0.1, 1)
      )
    }
  }
})

test_that("a separate search forest starts ordinary and prepared queries alike", {
  set.seed(702L)
  x <- matrix(rnorm(192), ncol = 4L)
  query <- x[1:8, ]
  for (alt in c(FALSE, TRUE)) {
    index <- rnnd_build(x, k = 6L, leaf_size = 3L, use_alt_metric = alt)
    index$graph <- NULL
    saved <- serialize(index, NULL)
    # A single full leaf finds the true neighbors even without graph search.
    forest <- rpf_build(
      x,
      n_trees = 1L,
      leaf_size = nrow(x),
      use_alt_metric = !alt
    )
    prepared <- rnnd_prepare(index, search_forest = forest)
    ordinary <- seeded_query(
      index,
      query,
      init = forest,
      max_search_fraction = 0
    )
    exact <- brute_force_knn_query(query, x, k = 6L, use_alt_metric = !alt)
    expect_identical(ordinary$result$idx, exact$idx)
    expect_equal(ordinary$result$dist, exact$dist)
    expect_identical(
      seeded_query(prepared, query, max_search_fraction = 0),
      ordinary
    )
    expect_identical(
      seeded_query(prepared, query, return_distances = FALSE),
      seeded_query(index, query, init = forest, return_distances = FALSE)
    )
    expect_identical(index, unserialize(saved))
  }
})

test_that("a supplied forest can prepare an index built without trees", {
  set.seed(703L)
  x <- matrix(runif(320) > 0.5, ncol = 8L)
  for (data in list(x, Matrix::Matrix(1 * x, sparse = TRUE))) {
    index <- rnnd_build(data, k = 6L, metric = "jaccard", init = "rand")
    expect_null(index$search_forest)
    forest <- rpf_build(data, metric = "jaccard", n_trees = 2L, leaf_size = 4L)
    prepared <- rnnd_prepare(index, search_forest = forest)
    query <- data[1:5, ]
    expect_identical(
      seeded_query(prepared, query, n_threads = 2L),
      seeded_query(index, query, init = forest, n_threads = 2L)
    )
  }
})

test_that("index searches reject a forest with a different metric", {
  x <- rbind(c(2, 0), c(1, 0.5), c(0, 1), c(-1, 0), c(0, -1), c(-2, -1))
  query <- matrix(c(1, 0), nrow = 1L)
  index <- rnnd_build(x, k = 4L)
  other <- rpf_build(x, metric = "cosine", n_trees = 1L)
  # The nearest point would change from row 2 to row 1.
  expect_error(rnnd_query(index, query, k = 1, init = other), "same metric")
  expect_error(rnnd_prepare(index, search_forest = other), "same metric")
  short <- rpf_build(x[-1, ], n_trees = 1L)
  expect_error(rnnd_prepare(index, search_forest = short), "6 reference")
})

test_that("prepared dense cosine queries preserve signed distances and search budgets", {
  set.seed(120L)
  reference <- matrix(rnorm(321L * 37L), nrow = 321L)
  reference[1L, ] <- 0
  reference[2L, ] <- -reference[3L, ]
  query <- rbind(reference[1:4, ], matrix(rnorm(12L * 37L), ncol = 37L))
  index <- rnnd_build(
    reference,
    k = 12L,
    metric = "cosine-preprocess",
    n_trees = 3L,
    leaf_size = 12L
  )
  prepared <- rnnd_prepare(index)
  run <- function(index, threads, fraction, k = 8L) {
    set.seed(291L)
    dqrng::dqset.seed(291L)
    result <- rnnd_query(
      index,
      query,
      k = k,
      max_search_fraction = fraction,
      n_threads = threads
    )
    list(result = result, rng = .Random.seed, dq = dq_checkpoint())
  }
  for (threads in c(0L, 2L)) {
    for (fraction in c(0, 7.25 / nrow(reference), 1)) {
      actual <- run(prepared, threads, fraction)
      expected <- run(index, threads, fraction)
      expect_identical(actual$result$idx, expected$result$idx)
      expect_lt(max(abs(actual$result$dist - expected$result$dist)), 1e-6)
      expect_identical(actual$result$dist[1L, ], rep(1, 8L))
      expect_identical(actual[c("rng", "dq")], expected[c("rng", "dq")])
    }
  }
  wide <- run(prepared, 0L, 0, k = 200L)$result
  expect_true(any(wide$dist[-1L, ] > 1))
})

test_that("prepared dense cosine preserves split ties, random fill and RNG", {
  set.seed(771L)
  # The odd reference count exercises the sampler's cached RNG word.
  reference <- matrix(rnorm(97L * 23L), nrow = 97L)
  query <- matrix(rnorm(71L * 23L), nrow = 71L)
  query[c(1L, 6L, 63L, 64L, 65L, 71L), ] <- 0
  dqrng::dqset.seed(771L)
  index <- rnnd_build(
    reference,
    k = 16L,
    metric = "cosine",
    use_alt_metric = FALSE,
    margin = "explicit",
    n_trees = 3L,
    n_search_trees = 1L,
    leaf_size = 8L,
    n_iters = 2L
  )
  prepared <- rnnd_prepare(index)
  run <- function(index, threads, fraction) {
    set.seed(291L)
    dqrng::dqset.seed(291L)
    result <- rnnd_query(
      index,
      query,
      k = 16L,
      max_search_fraction = fraction,
      n_threads = threads
    )
    list(result = result, rng = .Random.seed, dq = dq_checkpoint())
  }
  for (threads in c(0L, 2L)) {
    for (fraction in c(0, 1)) {
      expect_true(identical(
        run(prepared, threads, fraction),
        run(index, threads, fraction),
        num.eq = FALSE
      ))
    }
  }
})

test_that("prepared indexes own a snapshot and reject invalid inputs", {
  data <- matrix(0:63, ncol = 2)
  index <- rnnd_build(data, k = 4L, n_trees = 2L, n_iters = 1L)
  prepared <- rnnd_prepare(index)
  query <- data[1:3, , drop = FALSE]
  set.seed(401L)
  expected <- rnnd_query(prepared, query, k = 4L)

  bad_tree <- index
  bad_tree$search_forest$trees[[1L]]$children[1L, 1L] <- -1L
  expect_error(rnnd_prepare(bad_tree), "Invalid child")
  bad_reference <- index
  bad_reference$data[1L] <- Inf
  expect_error(rnnd_prepare(bad_reference), "finite numeric feature values")
  implicit <- index
  implicit$search_forest$margin <- "implicit"
  expect_error(rnnd_prepare(implicit), "explicit dense search forest")

  index$data[] <- -1L
  index$search_forest <- NULL
  rm(index)
  set.seed(401L)
  expect_identical(rnnd_query(prepared, query, k = 4L), expected)
  expect_error(
    rnnd_query(prepared, query, k = 4L, init = expected),
    "init must be NULL"
  )
  expect_error(
    rnnd_query(prepared, query[, 1L, drop = FALSE], k = 4L),
    "same number of features"
  )
  expect_error(rnnd_query(prepared, query, k = 33L), "between 1 and 32")
  expect_error(
    rnnd_query(prepared, query * Inf, k = 4L),
    "finite numeric feature values"
  )
  restored <- unserialize(serialize(prepared, NULL))
  expect_error(rnnd_query(restored, query, k = 4L), "Call rnnd_prepare\\(\\)")
})

test_that("prepared queries preserve the random stream across full rows", {
  set.seed(47L)
  reference <- matrix(seq_len(11L), ncol = 1L)
  index <- rnnd_build(
    reference,
    k = 4L,
    n_trees = 2L,
    leaf_size = 6L,
    n_iters = 1L
  )
  prepared <- rnnd_prepare(index)
  # The two leaves have five and six points. Alternate their queries so a
  # full row separates successive draws. A zero budget exposes the starts.
  query <- reference[rep(c(1L, 11L), 8L), , drop = FALSE]
  for (threads in c(0L, 2L)) {
    expect_identical(
      seeded_query(
        prepared,
        query,
        n_threads = threads,
        max_search_fraction = 0
      ),
      seeded_query(index, query, n_threads = threads, max_search_fraction = 0)
    )
  }
})

dense_prepared_metrics <- c(
  "alternative-cosine",
  "alternative-dot",
  "alternative-hellinger",
  "alternative-jaccard",
  "braycurtis",
  "canberra",
  "chebyshev",
  "correlation",
  "correlation-preprocess",
  "cosine",
  "cosine-preprocess",
  "dice",
  "dot",
  "euclidean",
  "hamming",
  "haversine",
  "hellinger",
  "jaccard",
  "jensenshannon",
  "kulsinski",
  "manhattan",
  "matching",
  "rogerstanimoto",
  "russellrao",
  "sokalmichener",
  "sokalsneath",
  "spearmanr",
  "sqeuclidean",
  "symmetrickl",
  "trueangular",
  "tsss",
  "yule"
)

for (metric in dense_prepared_metrics) {
  test_that(
    paste("prepared dense queries match ordinary queries for", metric),
    {
      set.seed(739L)
      data <- matrix(runif(56L * 11L, -1, 1), nrow = 56L)
      data[1L, ] <- 0
      data[49L, ] <- 0
      if (metric == "haversine") {
        data <- data[, 1:2]
      } else if (
        metric %in%
          c(
            "hellinger",
            "alternative-hellinger",
            "jensenshannon",
            "symmetrickl"
          )
      ) {
        data <- abs(data)
        data[data < 0.25] <- 0
      } else if (
        metric %in%
          c(
            "alternative-jaccard",
            "dice",
            "hamming",
            "jaccard",
            "kulsinski",
            "matching",
            "rogerstanimoto",
            "russellrao",
            "sokalmichener",
            "sokalsneath",
            "yule"
          )
      ) {
        data <- (data > 0) * 1
      } else if (metric == "spearmanr") {
        data <- round(data * 3)
        data[50L, ] <- 1
      }
      reference <- data[1:48, , drop = FALSE]
      query <- data[49:56, , drop = FALSE]
      alt_modes <- if (
        metric %in% c("dot", "euclidean", "hellinger", "jaccard")
      ) {
        c(TRUE, FALSE)
      } else {
        TRUE
      }
      for (alt in alt_modes) {
        index <- rnnd_build(
          reference,
          k = 8L,
          metric = metric,
          use_alt_metric = alt,
          margin = "explicit",
          n_trees = 2L,
          n_search_trees = 2L,
          n_iters = 1L
        )
        prepared <- rnnd_prepare(index)
        expect_identical(
          seeded_query(prepared, query),
          seeded_query(index, query)
        )
      }
    }
  )
}

test_that("prepared dense indexes apply metric-specific input validation", {
  coords <- cbind(seq(-0.6, 0.6, length.out = 16L), seq(0, 1, length.out = 16L))
  haversine <- rnnd_build(coords, k = 4L, metric = "haversine", n_iters = 1L)
  prepared <- rnnd_prepare(haversine)
  expect_error(
    rnnd_query(prepared, matrix(c(pi, 0), nrow = 1L), k = 4L),
    "expects radians"
  )
  haversine$data[1L, 1L] <- pi
  expect_error(rnnd_prepare(haversine), "expects radians")

  for (metric in c("hellinger", "jensenshannon", "symmetrickl")) {
    index <- rnnd_build(abs(coords), k = 4L, metric = metric, n_iters = 1L)
    prepared <- rnnd_prepare(index)
    query <- matrix(c(-1e-300, 1), nrow = 1L)
    expect_error(rnnd_query(prepared, query, k = 4L), "non-negative")
    index$data[1L, 1L] <- -1e-300
    expect_error(rnnd_prepare(index), "non-negative")
  }
})

logical_prepared_metrics <- c(
  "alternative-jaccard",
  "dice",
  "hamming",
  "jaccard",
  "kulsinski",
  "matching",
  "rogerstanimoto",
  "russellrao",
  "sokalmichener",
  "sokalsneath",
  "yule"
)

for (metric in logical_prepared_metrics) {
  test_that(
    paste("prepared logical queries match ordinary queries for", metric),
    {
      set.seed(739L)
      reference <- matrix(runif(48L * 65L) > 0.7, nrow = 48L)
      reference[1L, ] <- FALSE
      reference[2L, ] <- TRUE
      query <- rbind(
        reference[1:4, , drop = FALSE],
        matrix(runif(5L * 65L) > 0.5, nrow = 5L)
      )
      for (use_alt_metric in if (metric == "jaccard") {
        c(TRUE, FALSE)
      } else {
        TRUE
      }) {
        index <- rnnd_build(
          reference,
          k = 8L,
          metric = metric,
          margin = "implicit",
          use_alt_metric = use_alt_metric,
          n_trees = 2L,
          n_search_trees = 2L,
          leaf_size = 5L,
          n_iters = 1L
        )
        prepared <- rnnd_prepare(index)
        expect_identical(
          seeded_query(prepared, query),
          seeded_query(index, query)
        )
      }
    }
  )
}

test_that("Jaccard random fill completes short leaves before graph traversal", {
  reference <- diag(17L) != 0
  query <- reference[c(2L, 14L), , drop = FALSE]
  for (alt in c(TRUE, FALSE)) {
    set.seed(529L)
    index <- rnnd_build(
      reference,
      k = 5L,
      metric = "jaccard",
      use_alt_metric = alt,
      n_trees = 1L,
      leaf_size = 3L
    )
    for (handle in list(index, rnnd_prepare(index))) {
      set.seed(318L)
      result <- rnnd_query(handle, query, k = 16L, max_search_fraction = 0)
      for (i in seq_len(nrow(query))) {
        ids <- result$idx[i, ]
        expect_true(all(ids %in% seq_len(nrow(reference))))
        expect_length(unique(ids), 16L)
        expect_equal(result$dist[i, ], as.numeric(ids != c(2L, 14L)[i]))
      }
    }
  }
})

test_that("prepared logical indexes own a snapshot and validate inputs", {
  set.seed(739L)
  data <- matrix(runif(40L * 65L) > 0.7, nrow = 40L)
  index <- rnnd_build(data, k = 6L, metric = "jaccard", n_iters = 1L)
  before <- list(.Random.seed, dq_checkpoint(before_seed = 739L))
  prepared <- rnnd_prepare(index)
  expect_identical(list(.Random.seed, dq_checkpoint()), before)
  expect_s3_class(prepared, "rnndescent_prepared_index")
  query <- data[1:4, , drop = FALSE]
  set.seed(401L)
  expected <- rnnd_query(prepared, query, k = 6L)

  empty <- query[integer(), , drop = FALSE]
  expect_identical(seeded_query(prepared, empty), seeded_query(index, empty))
  expect_identical(
    seeded_query(prepared, query, n_threads = 2L),
    seeded_query(index, query, n_threads = 2L)
  )

  explicit <- index
  explicit$search_forest$margin <- "explicit"
  expect_error(rnnd_prepare(explicit), "implicit logical search forest")
  bad_tree <- index
  bad_tree$search_forest$trees[[1L]]$normal_indices[1L, 1L] <- nrow(data)
  expect_error(rnnd_prepare(bad_tree), "Invalid reference index")
  index$data[1L] <- NA
  expect_error(rnnd_prepare(index), "must not be NA")
  rm(index)

  unsupported <- rnnd_build(
    data,
    k = 6L,
    metric = "euclidean",
    margin = "implicit",
    n_iters = 1L
  )
  expect_error(rnnd_prepare(unsupported), "requires a packed metric")
  expect_error(rnnd_query(prepared, 1 * query, k = 6L), "dense logical query")
  expect_error(
    rnnd_query(prepared, query[, -1L], k = 6L),
    "same number of features"
  )
  expect_error(rnnd_query(prepared, query, k = 41L), "between 1 and 40")
  set.seed(401L)
  expect_identical(rnnd_query(prepared, query, k = 6L), expected)
  query[1L] <- NA
  expect_error(rnnd_query(prepared, query, k = 6L), "must not be NA")
})

sparse_prepared_metrics <- c(
  "alternative-cosine",
  "alternative-dot",
  "alternative-hellinger",
  "alternative-jaccard",
  "braycurtis",
  "canberra",
  "chebyshev",
  "correlation",
  "cosine",
  "dice",
  "dot",
  "euclidean",
  "hamming",
  "hellinger",
  "jaccard",
  "jensenshannon",
  "kulsinski",
  "manhattan",
  "matching",
  "rogerstanimoto",
  "russellrao",
  "sokalmichener",
  "sokalsneath",
  "spearmanr",
  "sqeuclidean",
  "symmetrickl",
  "trueangular",
  "tsss",
  "yule"
)

for (metric in sparse_prepared_metrics) {
  test_that(
    paste("prepared sparse queries match ordinary queries for", metric),
    {
      set.seed(739L)
      data <- matrix(sample(0:5, 32L * 8L, replace = TRUE), ncol = 8L)
      if (
        metric %in%
          c(
            "dice",
            "hamming",
            "jaccard",
            "alternative-jaccard",
            "kulsinski",
            "matching",
            "rogerstanimoto",
            "russellrao",
            "sokalmichener",
            "sokalsneath",
            "yule"
          )
      ) {
        data <- (data >= 3) * 1
      } else if (
        metric %in% c("cosine", "correlation", "dot", "alternative-dot")
      ) {
        negative_rows <- seq.int(1L, nrow(data), by = 2L)
        data[negative_rows, ] <- -data[negative_rows, ]
      }
      data <- Matrix::Matrix(data, sparse = TRUE)
      query <- data[c(2L, 4L, 6L, 8L, 11L), , drop = FALSE]
      alt_modes <- if (
        metric %in% c("euclidean", "dot", "hellinger", "jaccard")
      ) {
        c(TRUE, FALSE)
      } else {
        TRUE
      }
      for (use_alt_metric in alt_modes) {
        index <- rnnd_build(
          data,
          k = 6L,
          metric = metric,
          use_alt_metric = use_alt_metric,
          margin = if (metric == "hamming") "implicit" else "auto",
          n_trees = 2L,
          n_search_trees = 2L,
          leaf_size = 4L,
          n_iters = 1L
        )
        prepared <- rnnd_prepare(index)
        expect_identical(
          seeded_query(prepared, query),
          seeded_query(index, query)
        )
      }
    }
  )
}

test_that("prepared sparse cosine traversal preserves budgeted queries exactly", {
  set.seed(120L)
  reference <- matrix(rnorm(128L * 37L), nrow = 128L)
  query <- matrix(rnorm(16L * 37L), ncol = 37L)
  reference[abs(reference) < 0.8] <- 0
  query[abs(query) < 0.8] <- 0
  reference[1:2, ] <- 0
  reference[3L, ] <- -reference[4L, ]
  reference[5L, ] <- reference[4L, ] * (1 + seq_len(ncol(reference)) * 2^-22)
  reference[6:7, ] <- reference[6:7, ] * 2^-64
  reference[8:9, ] <- reference[8:9, ] * 2^48
  query <- Matrix::Matrix(
    rbind(reference[c(1L, 3L, 5L, 6L, 8L), ], query),
    sparse = TRUE
  )
  data <- Matrix::Matrix(reference, sparse = TRUE)
  set.seed(739L)
  dqrng::dqset.seed(739L)
  index <- rnnd_build(
    data,
    k = 12L,
    metric = "cosine",
    use_alt_metric = FALSE,
    n_trees = 3L,
    n_search_trees = 1L,
    leaf_size = 5L,
    n_iters = 2L
  )
  prepared <- rnnd_prepare(index)
  run <- function(index, threads, fraction) {
    set.seed(291L)
    dqrng::dqset.seed(291L)
    result <- rnnd_query(
      index,
      query,
      k = 8L,
      n_threads = threads,
      max_search_fraction = fraction
    )
    list(result = result, rng = .Random.seed, dq = dq_checkpoint())
  }
  fractions <- c(0, 8 / nrow(data), 1)
  for (threads in c(0L, 2L)) {
    expected <- lapply(fractions, function(f) run(index, threads, f))
    actual <- lapply(fractions, function(f) run(prepared, threads, f))
    expect_true(identical(actual, expected, num.eq = FALSE))
    expect_false(identical(actual[[1L]]$result$idx, actual[[2L]]$result$idx))
    expect_false(identical(actual[[2L]]$result$idx, actual[[3L]]$result$idx))
  }
})

test_that("prepared sparse indexes validate inputs and own their snapshot", {
  data <- Matrix::Matrix(matrix(0:39, ncol = 2L), sparse = TRUE)
  query <- data[1:3, , drop = FALSE]
  index <- rnnd_build(
    data,
    k = 4L,
    metric = "cosine",
    n_trees = 2L,
    leaf_size = 3L
  )
  index$search_forest$actual_metric <- "alternative-cosine"
  before <- list(.Random.seed, dq_checkpoint(before_seed = 739L))
  prepared <- rnnd_prepare(index)
  expect_identical(list(.Random.seed, dq_checkpoint()), before)

  set.seed(291L)
  expected <- rnnd_query(index, query, k = 4L)
  set.seed(291L)
  expect_identical(
    rnnd_query(prepared, Matrix::t(query), k = 4L, obs = "C"),
    expected
  )

  empty <- query[integer(), , drop = FALSE]
  expect_identical(seeded_query(prepared, empty), seeded_query(index, empty))
  expect_identical(
    seeded_query(prepared, query, n_threads = 2L),
    seeded_query(index, query, n_threads = 2L)
  )

  bad_tree <- index
  bad_tree$search_forest$trees[[1L]]$hyperplanes_ptr[1L] <- -1L
  expect_error(rnnd_prepare(bad_tree), "Invalid sparse storage")
  bad_tree <- rnnd_build(data, k = 4L, margin = "implicit", leaf_size = 3L)
  bad_tree$search_forest$trees[[1L]]$normal_indices[1L, 1L] <- nrow(data)
  expect_error(rnnd_prepare(bad_tree), "Invalid reference index")
  bad_data <- index
  bad_data$data@x[1L] <- Inf
  expect_error(rnnd_prepare(bad_data), "finite numeric feature values")
  expect_error(
    rnnd_query(prepared, as.matrix(query), k = 4L),
    "require a sparse query"
  )
  expect_error(
    rnnd_query(prepared, query[, 1L, drop = FALSE], k = 4L),
    "same number of features"
  )
  probability <- rnnd_prepare(rnnd_build(data, k = 4L, metric = "hellinger"))
  expect_error(rnnd_query(probability, -query, k = 4L), "non-negative")

  index$data@x[] <- 0
  index$search_forest <- NULL
  set.seed(291L)
  expect_identical(rnnd_query(prepared, query, k = 4L), expected)
  restored <- unserialize(serialize(prepared, NULL))
  expect_error(rnnd_query(restored, query, k = 4L), "Call rnnd_prepare\\(\\)")
})
