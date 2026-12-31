library(rnndescent)


test_that("zero descent iterations sort the initialized neighbor heaps", {
  # fmt: skip
  i10_rinit <- list(
    dist = matrix(
      c(
        0.812403840463596, 0.346410161513775, 0.994987437106621, 1.45945195193264,
        0.479583152331272, 0.547722557505166, 0.489897948556636, 0.424264068711929,
        0.787400787401181, 0.424264068711929, 0.469041575982343, 0.223606797749979,
        0.346410161513776, 0.547722557505166, 0.424264068711928, 1.45945195193264,
        1.3114877048604, 0.728010988928052, 0.33166247903554, 0.479583152331272,
        1.36747943311773, 0.678232998312527, 0.346410161513775, 0.932737905308882,
        0.678232998312527, 0.818535277187245, 0.458257569495584, 1.2328828005938,
        0.173205080756888, 0.58309518948453, 0.458257569495584, 1.16189500386223,
        0.818535277187245, 0.616441400296897, 1.36747943311773, 0.346410161513776,
        1.80831413200251, 0.58309518948453, 1.04403065089105, 1.36014705087354
      ),
      byrow = TRUE, nrow = 10, ncol = 4
    ),
    idx = matrix(
      c(
        6, 5, 1, 3,
        4, 3, 7, 2,
        3, 1, 7, 6,
        8, 1, 7, 0,
        9, 8, 2, 1,
        8, 6, 0, 7,
        5, 8, 7, 9,
        4, 8, 6, 0,
        6, 1, 5, 3,
        8, 5, 2, 1
      ) + 1,
      byrow = TRUE, nrow = 10, ncol = 4
    )
  )

  # fmt: skip
  expected_heap_sort_idx <- matrix(
    c(
      5, 6, 1, 7,
      2, 4, 7, 3,
      6, 4, 1, 7,
      8, 7, 1, 2,
      7, 2, 1, 8,
      0, 9, 6, 7,
      2, 7, 5, 0,
      4, 3, 6, 2,
      3, 7, 1, 4,
      5, 2, 6, 4
    ) + 1,
    byrow = TRUE, nrow = 10, ncol = 4
  )

  # fmt: skip
  expected_heap_sort_dist <- matrix(
    c(
      0.34641016, 0.81240384, 0.99498744, 1.161895,
      0.42426407, 0.47958315, 0.48989795, 0.54772256,
      0.2236068, 0.33166248, 0.42426407, 0.46904158,
      0.34641016, 0.42426407, 0.54772256, 0.78740079,
      0.17320508, 0.33166248, 0.47958315, 0.72801099,
      0.34641016, 0.58309519, 0.678233, 0.93273791,
      0.2236068, 0.45825757, 0.678233, 0.81240384,
      0.17320508, 0.42426407, 0.45825757, 0.46904158,
      0.34641016, 0.58309519, 0.6164414, 0.72801099,
      0.58309519, 1.04403065, 1.2328828, 1.3114877
    ),
    byrow = TRUE, nrow = 10, ncol = 4
  )

  heap_sorted <- nnd_knn(ui10, 4, n_iters = 0, init = i10_rinit)
  expect_equal(
    heap_sorted$idx,
    expected_heap_sort_idx,
    ignore_attr = "dimnames"
  )
  expect_equal(
    heap_sorted$dist,
    expected_heap_sort_dist,
    ignore_attr = "dimnames",
    tolerance = 1e-6
  )
})

test_that("Euclidean descent accepts matrices and data frames", {
  # fmt: skip
  expected_idx <- matrix(
    c(
      1, 6, 10, 3,
      2, 7, 3, 5,
      3, 7, 5, 2,
      4, 9, 8, 2,
      5, 8, 3, 7,
      6, 1, 3, 10,
      7, 3, 2, 5,
      8, 5, 4, 7,
      9, 4, 8, 2,
      10, 6, 1, 3
    ),
    byrow = TRUE, nrow = 10, ncol = 4
  )

  # distances from FNN
  # fmt: skip
  expected_dist <- matrix(
    c(
      0, 0.3464102, 0.6782330, 0.7000000,
      0, 0.3000000, 0.4242641, 0.4795832,
      0, 0.2236068, 0.3316625, 0.4242641,
      0, 0.3464102, 0.4242641, 0.5477226,
      0, 0.1732051, 0.3316625, 0.3464102,
      0, 0.3464102, 0.5000000, 0.5830952,
      0, 0.2236068, 0.3000000, 0.3464102,
      0, 0.1732051, 0.4242641, 0.4582576,
      0, 0.3464102, 0.5830952, 0.6164414,
      0, 0.5830952, 0.6782330, 1.0440307
    ),
    byrow = TRUE, nrow = 10, ncol = 4
  )

  set.seed(1337)
  output <- capture_everything({
    rnn <- nnd_knn(ui10, 4, verbose = FALSE)
  })
  expect_equal(rnn$idx, expected_idx, ignore_attr = "dimnames")
  expect_equal(
    rnn$dist,
    expected_dist,
    ignore_attr = "dimnames",
    tolerance = 1e-6
  )
  expect_equal(output, "character(0)")

  # default
  set.seed(1337)
  uiris_rnn <- nnd_knn(uirism, 15)
  expect_equal(sum(uiris_rnn$dist), ui_edsum, tolerance = 1e-3)

  # data frame can be input
  set.seed(1337)
  uiris_rnn <- nnd_knn(uiris, 15)
  expect_equal(sum(uiris_rnn$dist), ui_edsum, tolerance = 1e-3)
})

# Create external initialization
set.seed(1337)
iris_nbrs <- random_knn(uirism, 15)

test_that("Euclidean descent accepts and completes supplied initialization", {
  # initialize from existing knn graph
  set.seed(1337)
  iris_nnd <- nnd_knn(uirism, init = iris_nbrs)
  expect_equal(sum(iris_nnd$dist), ui_edsum, tolerance = 1e-3)

  # initialize from rp forest
  set.seed(1337)
  iris_nnd <- nnd_knn(uirism, k = 15, init = "tree")
  expect_equal(sum(iris_nnd$dist), ui_edsum, tolerance = 1e-3)

  # weight by degree
  set.seed(1337)
  iris_nndw <- nnd_knn(uirism, k = 15, init = "tree", weight_by_degree = TRUE)
  expect_equal(sum(iris_nndw$dist), ui_edsum, tolerance = 1e-3)

  # initialize from existing knn graph with missing data
  set.seed(1337)
  iris_nbrs_missing <- iris_nbrs
  iris_nbrs_missing$idx[1, ] <- rep(0, ncol(iris_nbrs_missing$idx))
  iris_nbrs_missing$dist[1, ] <-
    rep(NA, ncol(iris_nbrs_missing$dist))
  iris_nnd <- nnd_knn(uirism, init = iris_nbrs_missing)
  expect_equal(sum(iris_nnd$dist), ui_edsum, tolerance = 1e-3)

  # initialize from existing knn indices with missing data
  set.seed(1337)
  iris_nbrs_missing_idx <- iris_nbrs$idx
  iris_nbrs_missing_idx[1, ] <- rep(0L, ncol(iris_nbrs_missing_idx))
  iris_nnd <- nnd_knn(uirism, init = list(idx = iris_nbrs_missing_idx))
  expect_equal(sum(iris_nnd$dist), ui_edsum, tolerance = 1e-3)

  # initialize from existing knn indices
  set.seed(1337)
  iris_nnd <- nnd_knn(uirism, init = list(idx = iris_nbrs$idx))
  expect_equal(sum(iris_nnd$dist), ui_edsum, tolerance = 1e-3)

  # Use larger initialization for smaller k
  set.seed(1337)
  iris_nnd <- nnd_knn(uirism, init = random_knn(uirism, 20), k = 15)
  expect_equal(sum(iris_nnd$dist), ui_edsum, tolerance = 1e-3)
})

test_that("Euclidean descent preserves quality across construction options", {
  # high memory mode
  set.seed(1337)
  iris_nnd <- nnd_knn(uirism, init = iris_nbrs, low_memory = FALSE)
  expect_equal(sum(iris_nnd$dist), ui_edsum, tolerance = 1e-3)

  # init default with high memory
  set.seed(1337)
  uiris_rnn <- nnd_knn(uirism, 15, low_memory = FALSE)
  expect_equal(sum(uiris_rnn$dist), ui_edsum, tolerance = 1e-3)

  # max candidates
  set.seed(1337)
  iris_nnd <- nnd_knn(uirism, init = iris_nbrs, max_candidates = 10)
  expect_equal(sum(iris_nnd$dist), ui_edsum, tolerance = 1e-3)

  # turn off alt metric
  set.seed(1337)
  ui10_rnn <- nnd_knn(ui10, 4, use_alt_metric = FALSE)
  expect_equal(sum(ui10_rnn$dist), ui10_edsum, tolerance = 1e-3)

  # augment with random
  set.seed(1337)
  ui10_rnnk2 <- nnd_knn(ui10, 2, use_alt_metric = FALSE)
  ui10_rnn <- nnd_knn(ui10, 4, init = ui10_rnnk2)
  expect_equal(sum(ui10_rnn$dist), ui10_edsum, tolerance = 1e-3)
})

test_that("Euclidean descent rejects invalid controls and initialization", {
  # errors
  expect_error(nnd_knn(ui10), "provide k")
  expect_error(nnd_knn(ui10, k = 11), "k must be")
  expect_error(nnd_knn(ui10, k = 0), "k must be")
  expect_error(nnd_knn(ui10, k = 4, delta = -0.1), "delta must be")
  expect_error(nnd_knn(ui10, k = 4, delta = 1.1), "delta must be")
  expect_error(nnd_knn(ui10, k = 4, n_iters = 1.5), "n_iters must be")
  expect_error(
    nnd_knn(ui10, k = 4, max_candidates = 0),
    "max_candidates must be"
  )
  expect_error(
    nnd_knn(ui10, k = 4, max_candidates = 1.5),
    "max_candidates must be"
  )
  expect_error(rnnd_knn(ui10, k = 4, leaf_size = 0), "leaf_size must be")
  expect_error(
    nnd_knn(uirism, k = 15, init = iris_nbrs, metric = "not-a-real metric"),
    "metric"
  )
  expect_error(
    nnd_knn(
      uirism,
      init = list(dist = iris_nbrs$dist, idx = iris_nbrs$idx - 2)
    ),
    "initial neighbor graph indices must be between"
  )
  expect_error(
    nnd_knn(
      matrix(c(0, 0, 1, 1, 2, 2), ncol = 2, byrow = TRUE),
      k = 1,
      init = list(idx = matrix(4L, nrow = 3, ncol = 1))
    ),
    "initial neighbor graph indices must be between 1 and 3 or 0 for missing entries"
  )
})

test_that("descent and graph query APIs reject invalid n_threads values", {
  expect_error(nnd_knn(ui10, k = 4, n_threads = -1), "n_threads must be")

  ref_graph <- nnd_knn(ui6, k = 4)
  expect_error(
    graph_knn_query(
      reference = ui6,
      reference_graph = ref_graph,
      query = ui4,
      k = 4,
      n_threads = 1.5
    ),
    "n_threads must be"
  )
})

test_that("verbose descent reports convergence and the selected progress", {
  # verbosity
  msgs <- capture_everything(nnd_knn(ui10, 4, verbose = TRUE))
  expect_match(msgs, "\\*\\*\\*")
  expect_match(msgs, "Convergence")

  msgs <- capture_everything(nnd_knn(ui10, 4, verbose = TRUE, progress = "BAR"))
  expect_match(msgs, "\\*\\*\\*")
  expect_false(grepl("1 / ", msgs))

  msgs <- capture_everything(nnd_knn(
    ui10,
    4,
    verbose = TRUE,
    progress = "dist",
    n_iters = 10
  ))
  expect_match(msgs, "1 / 10")
  expect_match(msgs, "Convergence")
})

# Multi-threading ---------------------------------------------------------

test_that("threaded Euclidean descent preserves neighbor quality", {
  # multi-threading
  set.seed(1337)
  uiris_rnn <- nnd_knn(uirism, 15, n_threads = 1)
  expect_equal(sum(uiris_rnn$dist), ui_edsum, tolerance = 1e-3)

  # with caching
  set.seed(1337)
  uiris_rnn <- nnd_knn(uirism, 15, n_threads = 1, low_memory = FALSE)
  expect_equal(sum(uiris_rnn$dist), ui_edsum, tolerance = 1e-3)

  # initialize from existing knn indices
  set.seed(1337)
  iris_nnd <- nnd_knn(uirism, init = list(idx = iris_nbrs$idx), n_threads = 1)
  expect_equal(sum(iris_nnd$dist), ui_edsum, tolerance = 1e-3)
})

test_that("threaded Euclidean descent agrees with direct scores for each returned edge", {
  # Exercise full feature blocks and a tail, with duplicate and near-tied rows.
  set.seed(32L)
  x <- matrix(rnorm(64L * 31L), nrow = 64L)
  x[3:7, ] <- 0
  x[9, ] <- x[1, ]
  x[10, ] <- x[1, ] + 1e-6

  set.seed(819L)
  dqrng::dqset.seed(24L)
  graph <- rnnd_knn(x, k = 13L, init = "rand", n_iters = 2L, n_threads = 2L)

  # Scheduling can change the graph, and batched float sums can round
  # differently from scalar sums. Check every returned edge in Euclidean units.
  distances <- as.matrix(stats::dist(x))
  expected <- distances[cbind(c(row(graph$idx)), c(graph$idx))]
  expect_lt(max(abs(graph$dist - expected)), 2e-6)
  expect_true(all(graph$dist[expected == 0] == 0))
})

# Queries -----------------------------------------------------------------

set.seed(1337)
ui6_nnd <- nnd_knn(ui6, k = 4)
test_that("Euclidean queries preserve the reference graph", {
  ui6_nnd_idx_copy <- copy(ui6_nnd$idx)
  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6_nnd,
    query = ui4,
    k = 4
  )
  check_query_nbrs(
    nn = qnbrs4,
    query = ui4,
    ref_range = 1:6,
    query_range = 7:10,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs4$dist), ui4q_edsum, tolerance = 1e-6)
  expect_equal(ui6_nnd$idx, ui6_nnd_idx_copy)
})

set.seed(1337)
ui4_nnd <- nnd_knn(ui4, k = 4)
test_that("Euclidean queries agree with and without the alternative metric", {
  qnbrs6 <- graph_knn_query(
    reference = ui4,
    reference_graph = ui4_nnd,
    query = ui6,
    k = 4
  )
  check_query_nbrs(
    nn = qnbrs6,
    query = ui6,
    ref_range = 7:10,
    query_range = 1:6,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs6$dist), ui6q_edsum, tolerance = 1e-6)

  # turn off alt metric
  set.seed(1337)
  qnbrs6 <- graph_knn_query(
    reference = ui4,
    reference_graph = ui4_nnd,
    query = ui6,
    k = 4,
    use_alt_metric = FALSE
  )
  check_query_nbrs(
    nn = qnbrs6,
    query = ui6,
    ref_range = 7:10,
    query_range = 1:6,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs6$dist), ui6q_edsum, tolerance = 1e-6)
})

# initialize separately
rnbrs4 <- random_knn_query(reference = ui6, query = ui4, k = 4)
rnbrs4_idx_copy <- copy(rnbrs4$idx)
test_that("Euclidean queries accept varied initialization and counts", {
  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6_nnd,
    query = ui4,
    init = rnbrs4
  )
  check_query_nbrs(
    nn = qnbrs4,
    query = ui4,
    ref_range = 1:6,
    query_range = 7:10,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs4$dist), ui4q_edsum, tolerance = 1e-6)
  expect_equal(rnbrs4$idx, rnbrs4_idx_copy)

  # initialize separately and reduce graph
  rnbrs5 <- random_knn_query(reference = ui6, query = ui4, k = 5)
  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6_nnd,
    query = ui4,
    init = rnbrs5,
    k = 4
  )
  check_query_nbrs(
    nn = qnbrs4,
    query = ui4,
    ref_range = 1:6,
    query_range = 7:10,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs4$dist), ui4q_edsum, tolerance = 1e-6)

  # chop down reference index if needed
  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6_nnd,
    query = ui4,
    init = rnbrs5,
    k = 3
  )
  check_query_nbrs(
    nn = qnbrs4,
    query = ui4,
    ref_range = 1:6,
    query_range = 7:10,
    k = 3,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )

  # use k from reference indices
  qnbrs6 <- graph_knn_query(
    reference = ui4,
    reference_graph = ui4_nnd,
    query = ui6
  )
  check_query_nbrs(
    nn = qnbrs6,
    query = ui6,
    ref_range = 7:10,
    query_range = 1:6,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs6$dist), ui6q_edsum, tolerance = 1e-6)

  # initialize from existing knn indices
  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6_nnd,
    query = ui4,
    init = list(idx = rnbrs4$idx)
  )
  check_query_nbrs(
    nn = qnbrs4,
    query = ui4,
    ref_range = 1:6,
    query_range = 7:10,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs4$dist), ui4q_edsum, tolerance = 1e-6)
  expect_equal(rnbrs4$idx, rnbrs4_idx_copy)

  # initialize from existing knn indices with missing data
  set.seed(1337)
  rnbrs4_missing_idx <- rnbrs4$idx
  rnbrs4_missing_idx[1, ] <- rep(0L, ncol(rnbrs4_missing_idx))
  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6_nnd,
    query = ui4,
    init = list(idx = rnbrs4_missing_idx)
  )
  check_query_nbrs(
    nn = qnbrs4,
    query = ui4,
    ref_range = 1:6,
    query_range = 7:10,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs4$dist), ui4q_edsum, tolerance = 1e-6)
})

test_that("threaded queries preserve supplied initialization", {
  # multi-threading
  set.seed(1337)
  qnbrs6 <- graph_knn_query(
    reference = ui4,
    reference_graph = ui4_nnd,
    query = ui6,
    k = 4,
    n_threads = 1
  )
  check_query_nbrs(
    nn = qnbrs6,
    query = ui6,
    ref_range = 7:10,
    query_range = 1:6,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs6$dist), ui6q_edsum, tolerance = 1e-6)

  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6_nnd,
    query = ui4,
    k = 4,
    n_threads = 1
  )
  check_query_nbrs(
    nn = qnbrs4,
    query = ui4,
    ref_range = 1:6,
    query_range = 7:10,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs4$dist), ui4q_edsum, tolerance = 1e-6)

  # initialize from existing knn indices
  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6_nnd,
    query = ui4,
    init = list(idx = rnbrs4$idx),
    n_threads = 1
  )
  check_query_nbrs(
    nn = qnbrs4,
    query = ui4,
    ref_range = 1:6,
    query_range = 7:10,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs4$dist), ui4q_edsum, tolerance = 1e-6)
  expect_equal(rnbrs4$idx, rnbrs4_idx_copy)

  # initialize from existing matrix
  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6_nnd,
    query = ui4,
    init = rnbrs4$idx,
    n_threads = 1
  )
  check_query_nbrs(
    nn = qnbrs4,
    query = ui4,
    ref_range = 1:6,
    query_range = 7:10,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs4$dist), ui4q_edsum, tolerance = 1e-6)
  expect_equal(rnbrs4$idx, rnbrs4_idx_copy)
})

test_that("Euclidean queries fill initialization with too few neighbors", {
  # augment with random
  set.seed(1337)
  rnbrs2 <- random_knn_query(reference = ui6, query = ui4, k = 2)
  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6_nnd,
    query = ui4,
    init = rnbrs2,
    k = 4
  )
  check_query_nbrs(
    nn = qnbrs4,
    query = ui4,
    ref_range = 1:6,
    query_range = 7:10,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs4$dist), ui4q_edsum, tolerance = 1e-6)
})

test_that("query search budgets control exploration", {
  # max_search_fraction
  qnbrs4 <- graph_knn_query(
    reference = ui6,
    reference_graph = ui6_nnd,
    query = ui4,
    k = 4,
    max_search_fraction = 0.0,
    init = rnbrs4
  )
  expect_equal(qnbrs4, rnbrs4)

  budget_ref <- matrix(c(0, 0, 1, 0, 2, 0), ncol = 2, byrow = TRUE)
  budget_graph <- list(
    idx = matrix(c(3L, 2L, 3L), ncol = 1),
    dist = matrix(c(0.1, 0, 0), ncol = 1)
  )
  budget_query <- matrix(c(2.1, 0), nrow = 1)
  budget_init <- list(
    idx = matrix(1L, nrow = 1),
    dist = matrix(2.1, nrow = 1)
  )
  budgeted <- graph_knn_query(
    reference = budget_ref,
    reference_graph = budget_graph,
    query = budget_query,
    init = budget_init,
    k = 1,
    max_search_fraction = 1 / nrow(budget_ref)
  )
  expect_equal(budgeted$idx, matrix(3L, nrow = 1))
  expect_equal(budgeted$dist, matrix(0.1, nrow = 1), tolerance = 1e-6)
})

test_that("squared-Euclidean queries keep adjacency order and distance budgets", {
  reference <- matrix(c(10, 8, 6, 4, -4, 2, 0, 20), ncol = 1)
  query <- matrix(0)
  init <- list(idx = matrix(1L), dist = matrix(10))
  # The transposed search graph gives vertex 1 a visited edge, four
  # candidates (including a tie) and a closer fifth candidate.
  graph <- Matrix::sparseMatrix(
    i = c(1:6, 7L),
    j = c(rep(1L, 6L), 6L),
    x = 1,
    dims = c(8L, 8L)
  )
  expected <- c(1L, 2L, 3L, 4L, 4L, 6L, 7L)

  for (budget in 0:6) {
    result <- graph_knn_query(
      query = query,
      reference = reference,
      reference_graph = graph,
      init = init,
      k = 1,
      max_search_fraction = budget / nrow(reference),
      use_alt_metric = TRUE
    )
    idx <- expected[[budget + 1L]]
    expect_identical(result$idx, matrix(idx))
    expect_equal(result$dist, matrix(abs(reference[idx, 1L])))
  }
})

test_that("Euclidean queries reject invalid controls and graphs", {
  # errors
  expect_error(
    graph_knn_query(
      reference = ui4,
      reference_graph = ui4_nnd,
      query = ui6,
      k = 5
    ),
    "k must be"
  )
  expect_error(
    graph_knn_query(
      reference = ui4,
      reference_graph = ui4_nnd,
      query = ui6,
      k = 0
    ),
    "k must be"
  )
  expect_error(
    graph_knn_query(
      reference = ui4,
      reference_graph = ui4_nnd,
      query = ui6,
      k = 4,
      metric = "not-a-real metric"
    ),
    "metric"
  )
  expect_error(
    graph_knn_query(
      reference = ui6,
      reference_graph = ui6_nnd,
      query = ui4,
      init = rnbrs4,
      metric = "not-a-real metric"
    ),
    "metric"
  )
  expect_error(
    graph_knn_query(
      reference = ui6,
      reference_graph = ui6_nnd,
      query = ui4,
      k = 4,
      epsilon = -0.1
    ),
    "epsilon must be"
  )
  expect_error(
    graph_knn_query(
      reference = ui6,
      reference_graph = ui6_nnd,
      query = ui4,
      k = 4,
      max_search_fraction = 1.1
    ),
    "max_search_fraction must be"
  )
  expect_error(
    graph_knn_query(
      reference = matrix(0, nrow = 2, ncol = 2),
      reference_graph = ui6_nnd,
      query = matrix(0, nrow = 2, ncol = 3),
      k = 1
    ),
    "same number of features"
  )
  expect_error(
    graph_knn_query(
      reference = matrix(0, nrow = 2, ncol = 2),
      reference_graph = ui6_nnd,
      query = matrix(0, nrow = 3, ncol = 2),
      k = 1,
      obs = "C"
    ),
    "same number of features"
  )
  expect_error(
    graph_knn_query(
      reference = matrix(c(0, 0, 1, 1, 2, 2), ncol = 2, byrow = TRUE),
      reference_graph = Matrix::sparseMatrix(
        i = c(1L, 2L),
        j = c(2L, 1L),
        x = c(1, 1),
        dims = c(2, 2)
      ),
      query = matrix(c(2, 2), nrow = 1),
      k = 1,
      init = list(
        idx = matrix(1L, nrow = 1),
        dist = matrix(sqrt(8), nrow = 1)
      )
    ),
    "reference_graph must have dimensions 3 x 3"
  )
  mini_ref <- matrix(c(0, 0, 1, 1, 2, 2), ncol = 2, byrow = TRUE)
  mini_ref_graph <- nnd_knn(mini_ref, k = 1)
  bad_ref_graph <- mini_ref_graph
  bad_ref_graph$idx[1, 1] <- NA_integer_
  expect_error(
    graph_knn_query(
      reference = mini_ref,
      reference_graph = bad_ref_graph,
      query = matrix(c(2, 2), nrow = 1),
      k = 1
    ),
    "reference_graph indices must not be NA; use 0 for missing entries"
  )
  expect_error(
    graph_knn_query(
      reference = mini_ref,
      reference_graph = Matrix::sparseMatrix(
        i = c(1L, 2L, 3L),
        j = c(2L, 3L, 1L),
        x = c(1, 1, 1),
        dims = c(3L, 3L)
      ),
      query = matrix(c(2, 2), nrow = 1)
    ),
    "'k' is required for a sparse 'reference_graph' when 'init' is NULL",
    fixed = TRUE
  )
  expect_error(
    graph_knn_query(
      reference = mini_ref,
      reference_graph = mini_ref_graph,
      query = matrix(c(2, 2), nrow = 1),
      init = TRUE,
      k = 1
    ),
    "'init' must be NULL, a random projection forest, a neighbor-index matrix, or a graph list containing 'idx'",
    fixed = TRUE
  )
  expect_error(
    graph_knn_query(
      reference = mini_ref,
      reference_graph = mini_ref_graph,
      query = matrix(c(2, 2), nrow = 1),
      init = list(idx = matrix(4L, nrow = 1, ncol = 1)),
      k = 1
    ),
    "initial neighbor graph indices must be between 1 and 3 or 0 for missing entries"
  )
  expect_error(
    graph_knn_query(
      reference = mini_ref,
      reference_graph = mini_ref_graph,
      query = matrix(c(2, 2), nrow = 1),
      init = list(idx = matrix(c(1L, 2L), nrow = 2, ncol = 1)),
      k = 1
    ),
    "initial neighbor graph must have 1 rows"
  )
})

test_that("shared random fill completes feasible init graphs", {
  ref <- matrix(c(0, 0, 1, 0, 2, 0), ncol = 2, byrow = TRUE)
  dist_ref <- as.matrix(stats::dist(ref))
  missing_self_init <- list(
    idx = matrix(0L, nrow = 3, ncol = 3),
    dist = matrix(NA_real_, nrow = 3, ncol = 3)
  )

  set.seed(1)
  self_res <- nnd_knn(
    ref,
    k = 3,
    init = missing_self_init,
    n_iters = 0,
    use_alt_metric = FALSE
  )

  expect_false(any(self_res$idx == 0L))
  expect_false(anyNA(self_res$dist))
  for (i in seq_len(nrow(self_res$idx))) {
    expect_equal(sort(self_res$idx[i, ]), 1:3)
    ordered <- order(self_res$idx[i, ])
    expect_equal(
      unname(self_res$dist[i, ordered]),
      unname(dist_ref[i, self_res$idx[i, ordered]]),
      tolerance = 1e-6
    )
  }

  query <- matrix(c(0.1, 0), nrow = 1)
  search_graph <- prepare_search_graph(
    ref,
    brute_force_knn(ref, k = 3),
    use_alt_metric = FALSE,
    diversify_prob = NULL,
    pruning_degree_multiplier = NULL
  )
  missing_query_init <- list(
    idx = matrix(0L, nrow = 1, ncol = 3),
    dist = matrix(NA_real_, nrow = 1, ncol = 3)
  )

  set.seed(1)
  query_res <- graph_knn_query(
    reference = ref,
    reference_graph = search_graph,
    query = query,
    init = missing_query_init,
    k = 3,
    epsilon = 0,
    max_search_fraction = 0,
    use_alt_metric = FALSE
  )

  expect_equal(query_res$idx, matrix(1:3, nrow = 1))
  expect_equal(
    query_res$dist,
    matrix(c(0.1, 0.9, 1.9), nrow = 1),
    tolerance = 1e-6
  )
})

test_that("column oriented", {
  set.seed(1337)
  uiris_rnn <- nnd_knn(t(uirism), 15, obs = "C", n_threads = 2)
  expect_equal(sum(uiris_rnn$dist), ui_edsum, tolerance = 1e-3)

  set.seed(1337)
  ui4_nnd <- nnd_knn(ui4, k = 4)
  qnbrs6 <- graph_knn_query(
    reference = t(ui4),
    reference_graph = ui4_nnd,
    query = t(ui6),
    k = 4,
    obs = "C",
    n_threads = 2
  )
  check_query_nbrs(
    nn = qnbrs6,
    query = ui6,
    ref_range = 7:10,
    query_range = 1:6,
    k = 4,
    expected_dist = ui10_eucd,
    tolerance = 1e-6
  )
  expect_equal(sum(qnbrs6$dist), ui6q_edsum, tolerance = 1e-6)
})

test_that("sparse", {
  set.seed(1337)
  dznbrs <- nnd_knn(ui10z, k = 4, n_threads = 0, metric = "euclidean")
  set.seed(1337)
  spnbrs <- nnd_knn(
    ui10sp,
    k = 4,
    n_threads = 0,
    metric = "euclidean",
    use_alt_metric = TRUE
  )
  expect_equal(dznbrs, spnbrs)
  set.seed(1337)
  spnbrs <- nnd_knn(
    ui10sp,
    k = 4,
    n_threads = 0,
    metric = "euclidean",
    use_alt_metric = FALSE
  )
  expect_equal(dznbrs, spnbrs, tolerance = 1e-7)

  # sparse uncorrection
  set.seed(1337)
  spnbrs <- nnd_knn(
    ui10sp,
    k = 4,
    n_threads = 0,
    metric = "euclidean",
    init = random_knn(ui10sp, k = 4)
  )
  expect_equal(dznbrs, spnbrs, tolerance = 1e-7)

  g6 <- brute_force_knn(ui10z6, k = 4)
  set.seed(1337)
  dq4 <- graph_knn_query(
    reference = ui10z6,
    query = ui10z4,
    reference_graph = g6,
    k = 4
  )
  set.seed(1337)
  sq4 <- graph_knn_query(
    reference = ui10sp6,
    query = ui10sp4,
    reference_graph = g6,
    k = 4
  )
  expect_equal(sq4, dq4, tolerance = 1e-6)
})

test_that("query APIs reject mixed sparse/dense and logical/numeric inputs", {
  dense_ref <- matrix(c(0, 0, 1, 1, 2, 2), ncol = 2, byrow = TRUE)
  dense_query <- matrix(c(0.5, 0.5, 1.5, 1.5), ncol = 2, byrow = TRUE)
  sparse_ref <- Matrix::drop0(dense_ref)
  sparse_query <- Matrix::drop0(dense_query)

  sparse_msg <- "'query' and 'reference' must both be sparse or both be non-sparse"
  expect_error(
    brute_force_knn_query(query = dense_query, reference = sparse_ref, k = 1),
    sparse_msg
  )
  expect_error(
    random_knn_query(query = sparse_query, reference = dense_ref, k = 1),
    sparse_msg
  )
  expect_error(
    graph_knn_query(
      query = dense_query,
      reference = sparse_ref,
      reference_graph = NULL,
      k = 1
    ),
    sparse_msg
  )
  expect_error(
    rpf_knn_query(
      query = sparse_query,
      reference = dense_ref,
      forest = NULL,
      k = 1
    ),
    sparse_msg
  )

  logical_ref <- matrix(
    c(TRUE, FALSE, FALSE, TRUE, TRUE, TRUE),
    ncol = 2,
    byrow = TRUE
  )
  logical_query <- matrix(c(TRUE, TRUE, FALSE, TRUE), ncol = 2, byrow = TRUE)
  numeric_ref <- matrix(as.numeric(logical_ref), nrow = nrow(logical_ref))
  numeric_query <- matrix(
    as.numeric(logical_query),
    nrow = nrow(logical_query)
  )

  logical_msg <- "'query' and 'reference' must both be logical or both be non-logical"
  expect_error(
    brute_force_knn_query(
      query = numeric_query,
      reference = logical_ref,
      k = 1
    ),
    logical_msg
  )
  expect_error(
    random_knn_query(query = logical_query, reference = numeric_ref, k = 1),
    logical_msg
  )
  expect_error(
    graph_knn_query(
      query = numeric_query,
      reference = logical_ref,
      reference_graph = NULL,
      k = 1
    ),
    logical_msg
  )
  expect_error(
    rpf_knn_query(
      query = logical_query,
      reference = numeric_ref,
      forest = NULL,
      k = 1
    ),
    logical_msg
  )
})

test_that("descent and graph query normalize non-dgC sparse inputs", {
  data_r <- methods::as(ui10sp, "RsparseMatrix")
  ref_r <- methods::as(ui10sp6, "RsparseMatrix")
  query_r <- methods::as(ui10sp4, "RsparseMatrix")

  set.seed(1337)
  expected_nnd <- nnd_knn(ui10sp, k = 4, n_threads = 0, metric = "euclidean")
  set.seed(1337)
  observed_nnd <- nnd_knn(data_r, k = 4, n_threads = 0, metric = "euclidean")
  expect_equal(observed_nnd, expected_nnd, tolerance = 1e-6)

  ref_graph <- brute_force_knn(ui10sp6, k = 4)
  set.seed(1337)
  expected_query <- graph_knn_query(
    reference = ui10sp6,
    query = ui10sp4,
    reference_graph = ref_graph,
    k = 4
  )
  set.seed(1337)
  observed_query <- graph_knn_query(
    reference = ref_r,
    query = query_r,
    reference_graph = ref_graph,
    k = 4
  )
  expect_equal(observed_query, expected_query, tolerance = 1e-6)
})


test_that("full workflow", {
  iris_ref <- iris[iris$Species %in% c("setosa", "versicolor"), ]
  iris_query <- iris[iris$Species == "versicolor", ]

  set.seed(1337)
  iris_ref_graph <- nnd_knn(iris_ref, k = 4, init = "tree", ret_forest = TRUE)
  # keep the 5 best trees in the forest
  forest <- rpf_filter(iris_ref_graph, n_trees = 5)
  # expand the knn into a search graph
  iris_ref_search_graph <- prepare_search_graph(iris_ref, iris_ref_graph)
  # run the query with the improved graph and initialization
  iris_query_nn <- graph_knn_query(
    iris_query,
    iris_ref,
    iris_ref_search_graph,
    init = forest,
    k = 4,
    epsilon = 1.1
  )

  iris_qbf <- brute_force_knn_query(iris_query, iris_ref, k = 4)

  # there can be ties, so just check distances
  expect_equal(iris_query_nn$dist, iris_qbf$dist)

  # initializing from a forest means that the metric param is ignored
  iris_query_nnc <- graph_knn_query(
    iris_query,
    iris_ref,
    iris_ref_search_graph,
    init = forest,
    k = 4,
    epsilon = 1.1,
    metric = "cosine"
  )
  expect_equal(iris_query_nnc$dist, iris_qbf$dist)
})
