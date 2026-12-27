test_that("mutual selection backfills each row in rank order", {
  idx <- rbind(c(3, 1, 2), c(1, 0, 2), c(3, 2, 4), c(0, NA, 4))
  strict <- mutual_mask(idx)
  # A mutual neighbor later in the row already satisfies the minimum.
  expect_identical(which(strict), c(2L, 9L))
  filled <- mutual_mask(idx, min_neighbors = 1)
  expect_identical(which(filled), c(2L, 7L, 9L))
  expect_identical(rowSums(mutual_mask(idx, 3)), c(2, 1, 2, 0))
  expect_identical(knn_components(idx, strict)$sizes, c(2L, 1L, 1L))
  expect_identical(knn_components(idx, filled)$labels, c(1L, 1L, 1L, 2L))
})

test_that("discarded one-way links recover the original components", {
  graph <- list(
    idx = rbind(c(2, 1, 3), c(1, 0, 0), c(4, 2, 0), c(3, 0, 0), c(5, 0, 0)),
    dist = rbind(
      c(0, 0, 4),
      c(0, NA, NA),
      c(1, 3, NA),
      c(1, NA, NA),
      c(0, NA, NA)
    )
  )
  before <- serialize(graph, NULL)
  groups <- knn_components(graph, mutual_mask(graph))
  expect_identical(groups$sizes, c(2L, 2L, 1L))
  links <- component_links(groups$labels, neighbors = graph)
  expect_equal(links$from, 3)
  expect_equal(links$to, 2)
  expect_equal(links$distance, 3)
  expect_equal(links$rank, 2)
  forest <- component_forest(links, groups$labels)
  expect_identical(forest$labels, knn_components(graph)$labels)
  expect_identical(forest$n_components, 2L)
  expect_identical(serialize(graph, NULL), before)
})

test_that("listed contacts retain zero distances and break ties by original ID", {
  labels <- c("b", "b", "a", "a")
  graph <- list(
    idx = rbind(c(0, 4, 3), c(4, 2, 0), c(3, 1, 0), c(1, 2, 0)),
    dist = rbind(c(NA, 0, 0), c(0, 0, NA), c(0, 0, NA), c(0, 0, NA))
  )
  # The winning pair is 1-3. Row 3 lists row 1 at a better nonself rank.
  expect_equal(
    component_links(labels, neighbors = graph),
    data.frame(
      from = 3L,
      to = 1L,
      distance = 0,
      rank = 1L,
      group_from = "a",
      group_to = "b",
      method = "listed"
    )
  )
})

test_that("the forest skips cycles and accounts for isolated groups", {
  labels <- c(0, 7, 9, 10, 20)
  graph <- list(
    idx = rbind(c(2, 3), c(3, 0), c(4, 0), c(0, 0), c(0, 0)),
    dist = rbind(c(1, 3), c(2, NA), c(4, NA), c(NA, NA), c(NA, NA))
  )
  links <- component_links(labels, neighbors = graph)
  forest <- component_forest(links[4:1, ], labels)
  expect_equal(forest$edges$distance, c(1, 2, 4))
  expect_identical(forest$sizes, c(4L, 1L))

  empty <- truncate_knn(graph, 0)
  expect_identical(mutual_mask(empty), matrix(FALSE, 5, 0))
  expect_identical(knn_components(empty)$n_components, 5L)
  none <- component_links(labels, neighbors = empty)
  expect_identical(component_forest(none, labels)$labels, 1:5)
})

test_that("exhaustive links use the original metric, units and observation IDs", {
  x <- rbind(c(0, 0), c(3, 0), c(2, 2), c(8, 7), c(2, 2))
  labels <- c(0, 1, 1, 7, 7)
  for (metric in c("euclidean", "manhattan")) {
    links <- component_links(labels, data = x, metric = metric)
    expect_equal(nrow(links), 3)
    d <- as.matrix(dist(x, method = metric))
    for (i in seq_len(nrow(links))) {
      pair <- links[i, ]
      expect_equal(
        pair$distance,
        min(d[labels == pair$group_from, labels == pair$group_to]),
        tolerance = 1e-6
      )
      expect_equal(pair$distance, d[pair$from, pair$to], tolerance = 1e-6)
    }
    expect_identical(
      links,
      component_links(labels, data = t(x), metric = metric, obs = "C")
    )
    sparse <- Matrix::Matrix(x, sparse = TRUE)
    expect_equal(links, component_links(labels, data = sparse, metric = metric))
  }
  expect_equal(
    component_links(labels, data = x, metric = "sqeuclidean")$distance,
    c(0, 8, 8)
  )
  expect_equal(nrow(component_links(rep(1, 5), data = x)), 0)
})

test_that("invalid neighbor entries and mismatched partitions are rejected", {
  graph <- list(idx = matrix(c(2, 1)), dist = matrix(c(1, 1)))
  expect_error(knn_components(matrix(2)), "indices")
  expect_error(knn_components(graph, matrix(TRUE)), "mask")
  expect_error(mutual_mask(matrix(c(2, 1, 2, 0), 2)), "more than once")
  expect_error(mutual_mask(graph, 1.5), "min_neighbors")
  expect_error(component_links(1:2), "exactly one")
  expect_error(component_links(1:2, graph, data = matrix(1:2)), "exactly one")
  expect_error(component_links(1:2, graph, metric = "cosine"), "only")
  expect_error(component_links(c(1, NA), graph), "label")
  expect_error(component_links(1:3, data = matrix(1:2)), "observation")
  expect_error(component_links(1:2, data = matrix(letters[1:2])), "numeric")
  links <- component_links(1:2, graph)
  expect_error(component_forest(links, c(1, 1)), "labels")
  graph$dist[1] <- Inf
  expect_error(component_links(1:2, graph), "finite")
})
