test_that("dense leaf scores preserve degenerate and nearly equal rows", {
  set.seed(1)
  x <- matrix(as.double(sample.int(257, 12 * 13, replace = TRUE)), 12, 13)
  x[1:2, ] <- 0
  x[3, ] <- 1
  x[4, ] <- 2
  x[5:6, ] <- 0
  x[5, 1] <- x[6, 2] <- 1
  x[8, ] <- 4 * x[7, ]
  x[9, ] <- x[7, ]
  x[9, 1] <- x[9, 1] * 1.03
  x[10, ] <- 300 - x[7, ]
  for (metric in c("correlation", "hellinger")) {
    if (metric == "correlation") {
      centered <- x - rowMeans(x)
      norms <- sqrt(rowSums(centered^2))
      unit <- centered / ifelse(norms == 0, 1, norms)
      expected <- 1 - tcrossprod(unit)
      expected[norms == 0, norms == 0] <- 0
    } else {
      mass <- rowSums(x)
      roots <- sqrt(x / ifelse(mass == 0, 1, mass))
      expected <- as.matrix(dist(roots)) / sqrt(2)
      expected[outer(mass == 0, mass == 0, "!=")] <- 1
    }
    for (alt in if (metric == "hellinger") c(FALSE, TRUE) else FALSE) {
      g <- rpf_knn(
        x,
        k = nrow(x),
        metric = metric,
        use_alt_metric = alt,
        n_trees = 1,
        leaf_size = nrow(x),
        n_threads = 4
      )
      expect_true(all(g$idx > 0))
      selected <- expected[cbind(as.vector(row(g$idx)), as.vector(g$idx))]
      expect_equal_abs(as.vector(g$dist), selected, tolerance = 2e-6)
    }
  }
})

test_that("dense graph and index builds retain the raw RP partitions", {
  set.seed(44)
  x <- matrix(runif(80 * 17), 80, 17)
  for (metric in c("correlation", "hellinger")) {
    for (margin in c("explicit", "implicit")) {
      args <- list(
        metric = metric,
        margin = margin,
        n_trees = 3L,
        leaf_size = 12L,
        n_threads = 1L
      )
      build <- function(fun, data, ...) {
        set.seed(51)
        dqrng::dqset.seed(51)
        do.call(fun, c(list(data = data, ...), args))
      }
      raw <- build(rpf_build, x)
      index <- build(rnnd_build, x, k = 6L, n_iters = 2L, n_search_trees = 3L)
      expect_identical(
        index$search_forest,
        rpf_filter(index$graph, raw, n_trees = 3L, n_threads = 1L)
      )
      expect_identical(index$data, t(x))
      graph <- build(rnnd_knn, x, k = 6L, n_iters = 2L)
      expect_identical(index$graph, graph)
      expect_identical(
        build(rnnd_knn, t(x), k = 6L, n_iters = 2L, obs = "C"),
        graph
      )
      expected <- if (metric == "correlation") {
        1 - cor(t(x))
      } else {
        as.matrix(dist(sqrt(x / rowSums(x)))) / sqrt(2)
      }
      selected <- expected[cbind(
        as.vector(row(graph$idx)),
        as.vector(graph$idx)
      )]
      expect_equal_abs(as.vector(graph$dist), selected, tolerance = 2e-6)
    }
  }
})

test_that("parallel refinement preserves distances for normalized rows", {
  set.seed(822)
  x <- matrix(runif(113L * 17L), ncol = 17L)
  initial <- rnnd_knn(x, k = 9L, init = "rand", n_iters = 0L)
  for (metric in c("correlation", "hellinger")) {
    for (init in list("rand", initial$idx)) {
      graph <- rnnd_knn(
        x,
        k = 9L,
        init = init,
        metric = metric,
        n_iters = 3L,
        weight_by_degree = TRUE,
        n_threads = 4L
      )
      expect_true(all(graph$idx > 0L))
      expect_true(all(apply(graph$idx, 1L, anyDuplicated) == 0L))
      expected <- knn_distances(x, graph$idx, metric = metric)
      expect_equal_abs(graph$dist, expected$dist, tolerance = 2e-6)
    }
  }
})
