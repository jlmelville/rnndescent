test_that("search graph errors identify the malformed graph component", {
  data <- matrix(1:8, nrow = 4)
  graph <- brute_force_knn(data, k = 2)
  expect_error(
    prepare_search_graph(data, graph["dist"]),
    "matrix of neighbor indices in 'idx'"
  )
  graph$dist <- 1:8
  expect_error(
    prepare_search_graph(data, graph),
    "matrix of neighbor distances in 'dist'"
  )
  graph$dist <- matrix(0, 4, 1)
  expect_error(
    graph_knn_query(data, data, graph, k = 2),
    "'idx' and 'dist' must have the same dimensions"
  )
  empty <- list(idx = matrix(integer(), 4, 0), dist = matrix(numeric(), 4, 0))
  expect_error(prepare_search_graph(data, empty), "'k' must be greater than 0")
})

test_that("graph queries reject invalid sparse graph storage", {
  reference <- matrix(c(0, 0, 1, 1, 2, 2), ncol = 2, byrow = TRUE)
  graph <- Matrix::sparseMatrix(
    i = c(2L, 3L, 1L),
    j = c(1L, 2L, 3L),
    x = c(1, 1, 1),
    dims = c(3L, 3L)
  )
  corruptions <- list(
    function(x) {
      x@p <- x@p[-4L]
      x
    },
    function(x) {
      x@p <- c(0L, 2L, 1L, 3L)
      x
    },
    function(x) {
      x@p[4L] <- 4L
      x
    },
    function(x) {
      x@i[1L] <- -1L
      x
    },
    function(x) {
      x@i[1L] <- 3L
      x
    },
    function(x) {
      x@x <- x@x[-1L]
      x
    }
  )

  for (corrupt in corruptions) {
    expect_error(
      graph_knn_query(
        query = reference[1L, , drop = FALSE],
        reference = reference,
        reference_graph = corrupt(graph),
        k = 1L
      ),
      "reference_graph has invalid sparse storage",
      fixed = TRUE
    )
  }
})

test_that("native sparse graph construction validates compressed arrays", {
  invalid_graphs <- list(
    list(row_ptr = integer(), col_idx = integer(), dist = numeric()),
    list(row_ptr = c(1L, 1L), col_idx = integer(), dist = numeric()),
    list(row_ptr = c(0L, 2L, 1L), col_idx = 0L, dist = 1),
    list(row_ptr = c(0L, 1L, 3L), col_idx = c(1L, 0L), dist = c(1, 1)),
    list(row_ptr = c(0L, 1L, 2L), col_idx = c(2L, 0L), dist = c(1, 1)),
    list(row_ptr = c(0L, 1L, 2L), col_idx = c(1L, 0L), dist = 1)
  )

  for (graph in invalid_graphs) {
    expect_error(
      rnndescent:::rnn_degree_prune(graph, 1L, 0L),
      "Invalid sparse graph storage",
      fixed = TRUE
    )
  }
})
