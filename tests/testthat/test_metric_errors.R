test_that("unsupported metrics identify the name and data context", {
  data <- matrix(1:8, ncol = 2)
  dense_error <- expect_error(
    brute_force_knn(data, k = 2, metric = "euclidian"),
    "Unknown metric 'euclidian' for dense data",
    fixed = TRUE
  )
  sparse <- Matrix::Matrix(data, sparse = TRUE)
  sparse_error <- expect_error(
    brute_force_knn_query(sparse, sparse, k = 2, metric = "bad%metric"),
    "Unknown metric 'bad%metric' for sparse data",
    fixed = TRUE
  )
  logical_error <- expect_error(
    rnnd_build(data > 3, k = 2, metric = "bad%metric"),
    "Unknown metric 'bad%metric' for dense data",
    fixed = TRUE
  )

  for (error in list(dense_error, sparse_error, logical_error)) {
    message <- conditionMessage(error)
    expect_match(message, "euclidean", fixed = TRUE)
    expect_match(message, "spearmanr", fixed = TRUE)
    expect_false(grepl("alternative-", message, fixed = TRUE))
  }
  expect_match(conditionMessage(dense_error), "haversine")
  expect_match(conditionMessage(logical_error), "cosine-preprocess")
  expect_false(grepl("haversine|preprocess", conditionMessage(sparse_error)))
})
