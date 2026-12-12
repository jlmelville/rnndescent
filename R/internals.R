# Internals ---------------------------------------------------------------

.onUnload <- function(libpath) {
  rnn_release_prepared_indexes()
  library.dynam.unload("rnndescent", libpath)
}

check_k <- function(k, max_k, name = "data") {
  if (!is_single_finite_number(k) || k < 1 || k > max_k || k != floor(k)) {
    if (isTRUE(max_k == 0)) {
      stop(name, " must contain at least one observation")
    }
    stop("k must be a single integer between 1 and ", max_k)
  }
}

check_count <- function(x, name, min = 1L, max = NULL) {
  if (
    !is_single_finite_number(x) ||
      x < min ||
      x != floor(x) ||
      (!is.null(max) && x > max)
  ) {
    if (is.null(max)) {
      stop(name, " must be a single integer >= ", min)
    }
    stop(name, " must be a single integer between ", min, " and ", max)
  }

  as.integer(x)
}

check_optional_count <- function(x, name, min = 1L, max = NULL) {
  if (is.null(x)) {
    return(NULL)
  }

  check_count(x, name, min = min, max = max)
}

check_n_threads <- function(n_threads) {
  check_count(n_threads, "n_threads", min = 0L, max = .Machine$integer.max)
}

check_matching_features <- function(reference, query, obs) {
  n_features <- switch(obs, R = ncol, C = nrow, stop("Unknown obs type"))
  query_n_features <- n_features(query)
  reference_n_features <- n_features(reference)
  if (query_n_features != reference_n_features) {
    stop(
      "query and reference must have the same number of features, but query has ",
      query_n_features,
      " and reference has ",
      reference_n_features
    )
  }
}

is_single_finite_number <- function(x) {
  is.numeric(x) && length(x) == 1L && !is.na(x) && is.finite(x)
}

check_nonnegative_number <- function(x, name) {
  if (!is_single_finite_number(x) || x < 0) {
    stop(name, " must be a single finite number >= 0")
  }
}

check_unit_interval <- function(x, name) {
  if (!is_single_finite_number(x) || x < 0 || x > 1) {
    stop(name, " must be a single finite number between 0 and 1")
  }
}

check_query_search_controls <- function(epsilon, max_search_fraction) {
  check_nonnegative_number(epsilon, "epsilon")
  check_unit_interval(max_search_fraction, "max_search_fraction")
}

check_delta <- function(delta) {
  check_unit_interval(delta, "delta")
}

check_square_graph <- function(
  graph,
  n_reference,
  graph_name = "graph",
  n_label = "observations"
) {
  if (is.list(graph)) {
    graph <- check_graph(graph)
    graph_n_reference <- nrow(graph$idx)
    if (graph_n_reference != n_reference) {
      stop(
        graph_name,
        " must describe ",
        n_reference,
        " ",
        n_label,
        ", but has ",
        graph_n_reference
      )
    }

    check_graph_entries(graph, n_reference, graph_name)
    return(graph)
  }

  if (methods::is(graph, "sparseMatrix")) {
    graph_validity <- methods::validObject(graph, test = TRUE)
    if (!isTRUE(graph_validity)) {
      stop(
        graph_name,
        " has invalid sparse storage: ",
        paste(graph_validity, collapse = "; ")
      )
    }
    graph_dim <- dim(graph)
    if (graph_dim[1] != n_reference || graph_dim[2] != n_reference) {
      stop(
        graph_name,
        " must have dimensions ",
        n_reference,
        " x ",
        n_reference,
        ", but has ",
        graph_dim[1],
        " x ",
        graph_dim[2]
      )
    }
    return(graph)
  }

  stop(
    "'",
    graph_name,
    "' must be either a list with idx/dist matrices or a sparseMatrix"
  )
}

check_reference_graph_size <- function(reference_graph, n_reference) {
  check_square_graph(
    reference_graph,
    n_reference,
    graph_name = "reference_graph",
    n_label = "reference observations"
  )
}

check_graph <- function(idx, dist = NULL, k = NULL) {
  if (is.null(dist) && is.list(idx)) {
    dist <- idx$dist
  }
  if (is.list(idx)) {
    idx <- idx$idx
  }
  check_graph_matrices(idx, dist)
  if (is.null(k)) {
    k <- ncol(idx)
  }
  valid_k <- k > 0
  if (!(is.logical(valid_k) && !anyNA(valid_k) && all(valid_k))) {
    stop("'k' must be greater than 0")
  }
  list(idx = idx, dist = dist, k = k)
}

check_graph_matrices <- function(idx, dist) {
  if (!methods::is(idx, "matrix")) {
    stop("Expected a matrix of neighbor indices in 'idx'")
  }
  if (!methods::is(dist, "matrix")) {
    stop("Expected a matrix of neighbor distances in 'dist'")
  }
  if (!identical(dim(idx), dim(dist))) {
    stop("'idx' and 'dist' must have the same dimensions")
  }
}

# Existing callers check NA, missing entries and reference bounds first.
check_graph_indices <- function(idx, graph_name) {
  if (
    !is.integer(idx) &&
      !all(is.finite(idx) & idx == floor(idx) & idx <= .Machine$integer.max)
  ) {
    stop(
      graph_name,
      " indices must be finite whole numbers no greater than ",
      .Machine$integer.max
    )
  }
}

check_init_graph <- function(nn, n_points, n_reference) {
  if (!is.list(nn)) {
    stop("initial neighbor graph must be a list")
  }
  if (is.null(nn$idx)) {
    stop("initial neighbor graph must contain an 'idx' component")
  }
  if (!methods::is(nn$idx, "matrix")) {
    stop("initial neighbor graph 'idx' must be a matrix")
  }

  if (!is.null(nn$dist)) {
    if (!methods::is(nn$dist, "matrix")) {
      stop("initial neighbor graph 'dist' must be a matrix")
    }
    if (!isTRUE(all(dim(nn$idx) == dim(nn$dist)))) {
      stop(
        "initial neighbor graph 'idx' and 'dist' must have the same dimensions"
      )
    }
  }

  if (nrow(nn$idx) != n_points) {
    stop(
      "initial neighbor graph must have ",
      n_points,
      " rows, but has ",
      nrow(nn$idx)
    )
  }

  check_candidate_indices(nn$idx, n_reference, "initial neighbor graph")
  nn
}

check_candidate_indices <- function(idx, n_reference, graph_name) {
  if (anyNA(idx)) {
    stop(graph_name, " indices must not be NA; use 0 for missing entries")
  }
  if (any((idx != 0L & idx < 1L) | idx > n_reference)) {
    stop(
      graph_name,
      " indices must be between 1 and ",
      n_reference,
      " or 0 for missing entries"
    )
  }
  check_graph_indices(idx, graph_name)
}

check_graph_entries <- function(graph, n_reference, graph_name) {
  check_candidate_indices(graph$idx, n_reference, graph_name)
  if (any((graph$idx == 0L) != is.na(graph$dist))) {
    stop(
      graph_name,
      " must use idx = 0 and dist = NA together for missing entries"
    )
  }
}

# Data and query are column-oriented. Zero indices are filled by the caller.
prepare_init_graph <- function(
  nn,
  k,
  data,
  query = NULL,
  metric = "euclidean",
  n_threads = 0,
  verbose = FALSE
) {
  if (is.matrix(nn)) {
    nn <- list(idx = nn)
  }
  n_reference <- ncol(data)
  n_points <- if (is.null(query)) n_reference else ncol(query)
  nn <- check_init_graph(nn, n_points, n_reference)

  if (ncol(nn$idx) > k) {
    nn$idx <- nn$idx[, seq_len(k), drop = FALSE]
    if (!is.null(nn$dist)) {
      nn$dist <- nn$dist[, seq_len(k), drop = FALSE]
    }
  }
  if (is.null(nn$dist)) {
    tsmessage("Generating distances for initial indices")
    nn <- score_knn_indices(data, nn$idx, query, metric, n_threads, verbose)
  }
  extra <- k - ncol(nn$idx)
  if (extra > 0) {
    nn$idx <- cbind(nn$idx, matrix(0L, n_points, extra))
    nn$dist <- cbind(nn$dist, matrix(NA_real_, n_points, extra))
  }
  nn
}

# Column-oriented inputs and validated indices.
score_knn_indices <- function(data, idx, query, metric, n_threads, verbose) {
  if (!is.null(query)) {
    if (is_sparse(data)) {
      return(rnn_sparse_idx_to_graph_query(
        ref_ind = data@i,
        ref_ptr = data@p,
        ref_data = data@x,
        query_ind = query@i,
        query_ptr = query@p,
        query_data = query@x,
        ndim = nrow(data),
        idx = idx,
        metric = metric,
        n_threads = n_threads,
        verbose = verbose
      ))
    }
    scorer <- if (is.logical(data)) {
      rnn_logical_idx_to_graph_query
    } else {
      rnn_idx_to_graph_query
    }
    return(scorer(data, query, idx, metric, n_threads, verbose))
  }

  if (is_sparse(data)) {
    return(rnn_sparse_idx_to_graph_self(
      ind = data@i,
      ptr = data@p,
      data = data@x,
      ndim = nrow(data),
      idx = idx,
      metric = metric,
      n_threads = n_threads,
      verbose = verbose
    ))
  }
  scorer <- if (is.logical(data)) {
    rnn_logical_idx_to_graph_self
  } else {
    rnn_idx_to_graph_self
  }
  scorer(data, idx, metric, n_threads, verbose)
}

get_reference_graph_k <- function(reference_graph) {
  ncol(reference_graph$idx)
}

normalize_nnd_init <- function(init) {
  if (is.character(init)) match.arg(tolower(init), c("rand", "tree")) else init
}

find_margin_method <- function(margin, metric, data) {
  margin <- match.arg(tolower(margin), c("auto", "explicit", "implicit"))
  if (margin %in% c("explicit", "implicit")) {
    return(margin)
  }
  if (is.logical(data) && is_binary_metric(metric)) {
    "implicit"
  } else {
    "explicit"
  }
}

check_sparse <- function(reference, query) {
  n_sparse_input <- 0
  if (is_sparse(reference)) {
    n_sparse_input <- n_sparse_input + 1
  }
  if (is_sparse(query)) {
    n_sparse_input <- n_sparse_input + 1
  }
  if (n_sparse_input == 1) {
    stop("'query' and 'reference' must both be sparse or both be non-sparse")
  }

  # let's also check logical in here too
  n_logical <- 0
  if (is.logical(reference)) {
    n_logical <- n_logical + 1
  }
  if (is.logical(query)) {
    n_logical <- n_logical + 1
  }
  if (n_logical == 1) {
    stop("'query' and 'reference' must both be logical or both be non-logical")
  }
}

is_sparse <- function(x) {
  methods::is(x, "sparseMatrix")
}

validate_merge_graphs <- function(graphs, is_query) {
  validate_nn_graph(graphs[[1L]], is_query = is_query)
  if (ncol(graphs[[1L]]$idx) == 0L) {
    stop("First NN graph must contain at least one neighbor column")
  }
  first_nr <- nrow(graphs[[1L]]$idx)
  for (graph in graphs[-1L]) {
    validate_nn_graph(graph, is_query = is_query)
    nr <- nrow(graph$idx)
    if (nr != first_nr) {
      stop("Graphs must have same number of rows, but are ", first_nr, ", ", nr)
    }
  }
}

validate_nn_graph <- function(nn_graph, is_query = FALSE) {
  if (is.null(nn_graph$idx)) {
    stop("NN graph must contain 'idx' matrix")
  }
  if (is.null(nn_graph$dist)) {
    stop("NN graph must contain 'dist' matrix")
  }
  nr <- nrow(nn_graph$idx)
  nc <- ncol(nn_graph$idx)
  validate_nn_graph_matrix(nn_graph$dist, nr, nc, msg = "'dist'")

  if (anyNA(nn_graph$idx)) {
    stop("NN graph indices must not be NA; use 0 for missing entries")
  }

  missing_idx <- nn_graph$idx == 0L
  missing_dist <- is.na(nn_graph$dist)
  if (any(missing_idx != missing_dist)) {
    stop("NN graph must use idx = 0 and dist = NA together for missing entries")
  }

  if (is_query) {
    bad_idx <- !missing_idx & nn_graph$idx < 1L
    if (any(bad_idx)) {
      stop("Query NN graph indices must be >= 1 or 0 for missing entries")
    }
  } else {
    bad_idx <- !missing_idx & (nn_graph$idx < 1L | nn_graph$idx > nr)
    if (any(bad_idx)) {
      stop(
        "NN graph indices must be between 1 and ",
        nr,
        " or 0 for missing entries"
      )
    }
  }
  check_graph_indices(nn_graph$idx, "NN graph")
}

validate_nn_graph_matrix <- function(nn, nr, nc, msg = "matrix") {
  nnr <- nrow(nn)
  nnc <- ncol(nn)
  if (nr != nnr) {
    stop(msg, " has ", nnr, " rows; 'idx' has ", nr)
  }
  if (nc != nnc) {
    stop(msg, " has ", nnc, " columns; 'idx' has ", nc)
  }
}

default_n_trees <- function(n_obs) {
  min(32, 5 + as.integer(round(n_obs^0.25)))
}

uses_normalized_build_rows <- function(metric) {
  metric %in% c("correlation", "hellinger", "alternative-hellinger")
}

# These metrics use numeric feature values even when supplied as logicals.
dense_build_input <- function(data, metric) {
  if (
    is.logical(data) && is.matrix(data) && uses_normalized_build_rows(metric)
  ) {
    if (anyNA(data)) {
      stop("Logical feature values must not be NA")
    }
    storage.mode(data) <- "double"
  }
  data
}

only_tree_controls <- function(init_args) {
  all(
    names(init_args) %in% c("n_trees", "leaf_size", "max_tree_depth", "margin")
  )
}

# Keep eligible observations in rows for a single native import. Other
# builders and retained forests consume observations in columns.
descent_input <- function(data, obs, metric, init, init_args, ret_forest) {
  rows <- obs == "R" &&
    is.double(data) &&
    is.matrix(data) &&
    !is.object(data) &&
    identical(init, "tree") &&
    !ret_forest &&
    (is.null(init_args) || is.list(init_args)) &&
    only_tree_controls(init_args) &&
    (is.null(init_args$margin) ||
      find_margin_method(init_args$margin, metric, data) == "explicit")
  if (obs == "R" && !rows) {
    data <- Matrix::t(data)
  }
  list(matrix = data, rows = rows)
}

# called by rpf_knn and nnd_knn
rpf_knn_impl <-
  function(
    data,
    k,
    metric,
    use_alt_metric,
    actual_metric,
    include_self,
    ret_forest,
    leaf_size = NULL,
    max_tree_depth = 200,
    n_trees = NULL,
    margin = "auto",
    n_threads = 0,
    verbose = FALSE,
    unzero = TRUE,
    descent_args = NULL,
    row_graph = FALSE
  ) {
    if (is.null(n_trees)) {
      n_trees <- default_n_trees(if (row_graph) nrow(data) else ncol(data))
    }
    if (is.null(leaf_size)) {
      leaf_size <- max(10, k)
    }
    n_trees <- check_count(n_trees, "n_trees")
    leaf_size <- check_count(leaf_size, "leaf_size")
    max_tree_depth <- check_count(max_tree_depth, "max_tree_depth", min = 0L)

    margin <- find_margin_method(margin, metric, data)
    data <- dense_build_input(data, actual_metric)

    tsmessage(
      thread_msg(
        "Calculating rp tree k-nearest neighbors with k = ",
        k,
        " n_trees = ",
        n_trees,
        " max leaf size = ",
        leaf_size,
        " margin = '",
        margin,
        "'",
        n_threads = n_threads
      )
    )

    if (is.logical(data) && !is.null(descent_args)) {
      res <- do.call(
        rnn_binary_tree_descent,
        c(
          list(
            data = data,
            k = k,
            n_trees = n_trees,
            leaf_size = leaf_size,
            max_tree_depth = max_tree_depth,
            ret_forest = ret_forest
          ),
          descent_args
        )
      )
    } else if (margin == "implicit") {
      if (is_sparse(data)) {
        res <- rnn_sparse_rp_tree_knn_implicit(
          ind = data@i,
          ptr = data@p,
          data = data@x,
          ndim = nrow(data),
          nnbrs = k,
          metric = actual_metric,
          n_trees = n_trees,
          leaf_size = leaf_size,
          max_tree_depth = max_tree_depth,
          include_self = include_self,
          ret_forest = ret_forest,
          unzero = unzero,
          n_threads = n_threads,
          verbose = verbose
        )
      } else if (is.logical(data)) {
        res <- rnn_logical_rp_tree_knn_implicit(
          data,
          k,
          actual_metric,
          n_trees = n_trees,
          leaf_size = leaf_size,
          max_tree_depth = max_tree_depth,
          include_self = include_self,
          ret_forest = ret_forest,
          unzero = unzero,
          n_threads = n_threads,
          verbose = verbose
        )
      } else {
        res <- rnn_rp_tree_knn_implicit(
          data,
          k,
          actual_metric,
          n_trees = n_trees,
          leaf_size = leaf_size,
          max_tree_depth = max_tree_depth,
          include_self = include_self,
          ret_forest = ret_forest,
          unzero = unzero,
          n_threads = n_threads,
          verbose = verbose,
          descent = descent_args
        )
      }
    } else {
      if (is_sparse(data)) {
        res <- rnn_sparse_rp_tree_knn_explicit(
          ind = data@i,
          ptr = data@p,
          data = data@x,
          ndim = nrow(data),
          nnbrs = k,
          metric = actual_metric,
          n_trees = n_trees,
          leaf_size = leaf_size,
          max_tree_depth = max_tree_depth,
          include_self = include_self,
          ret_forest = ret_forest,
          unzero = unzero,
          n_threads = n_threads,
          verbose = verbose
        )
      } else {
        # no logical code path here: explicit margin doesn't lend itself
        # easily to the logical-specialized metrics so if you want to do that
        # you should use implicit margin
        if (is.logical(data) && anyNA(data)) {
          stop("Logical feature values must not be NA")
        }
        res <- rnn_rp_tree_knn_explicit(
          data,
          k,
          actual_metric,
          n_trees = n_trees,
          leaf_size = leaf_size,
          max_tree_depth = max_tree_depth,
          include_self = include_self,
          ret_forest = ret_forest,
          unzero = unzero,
          n_threads = n_threads,
          verbose = verbose,
          row_descent = descent_args,
          obs_rows = row_graph
        )
      }
    }

    if (ret_forest) {
      res$forest <-
        set_forest_data(
          res$forest,
          use_alt_metric,
          metric,
          is_sparse(data),
          build_data = data
        )
    }

    # can't apply uncorrection here as we are not necessarily finishing the
    # search at this point (could be e.g. initializing NND)
    res
  }

set_forest_data <- function(
  forest,
  use_alt_metric,
  metric,
  is_sparse,
  build_data = NULL
) {
  if (
    is_packed_jaccard(metric, build_data) &&
      use_alt_metric &&
      identical(forest$actual_metric, "jaccard")
  ) {
    # Tree seeding and graph traversal share the query score.
    forest$actual_metric <- find_alt_metric(metric)
  }
  forest$use_alt_metric <- use_alt_metric
  forest$original_metric <- metric
  forest$sparse <- is_sparse
  forest$type <- "rnndescent:rpforest"
  forest
}

is_rpforest <- function(forest) {
  !is.null(forest$type) && forest$type == "rnndescent:rpforest"
}

check_rpforest_matches_reference <- function(
  forest,
  n_reference,
  n_features = NULL,
  reference_is_sparse
) {
  if (!is.list(forest)) {
    stop("'forest' must be a list")
  }
  if (is.null(forest$margin)) {
    stop("'forest' must contain a 'margin' component")
  }
  if (reference_is_sparse && !isTRUE(forest$sparse)) {
    stop("A dense forest cannot be used with a sparse 'reference'")
  }
  if (!reference_is_sparse && isTRUE(forest$sparse)) {
    stop("A sparse forest cannot be used with a dense 'reference'")
  }

  if (
    is.null(forest$trees) || !is.list(forest$trees) || length(forest$trees) < 1
  ) {
    stop("'forest$trees' must be a non-empty list")
  }

  tree_n_items <- vapply(
    forest$trees,
    function(tree) {
      length(tree$indices)
    },
    integer(1)
  )
  bad_tree <- which(tree_n_items != n_reference)
  if (length(bad_tree) > 0) {
    stop(
      "forest must describe ",
      n_reference,
      " reference observations, but tree ",
      bad_tree[1],
      " has ",
      tree_n_items[bad_tree[1]]
    )
  }

  if (
    !is.null(n_features) &&
      identical(forest$margin, "explicit") &&
      !isTRUE(forest$sparse)
  ) {
    tree_n_features <- vapply(
      forest$trees,
      function(tree) {
        if (is.null(tree$hyperplanes)) {
          return(NA_integer_)
        }
        ncol(tree$hyperplanes)
      },
      integer(1)
    )

    missing_hyperplanes <- which(is.na(tree_n_features))
    if (length(missing_hyperplanes) > 0) {
      stop(
        "Explicit dense forest tree ",
        missing_hyperplanes[1],
        " must contain 'hyperplanes'"
      )
    }

    bad_feature_tree <- which(tree_n_features != n_features)
    if (length(bad_feature_tree) > 0) {
      stop(
        "forest must describe ",
        n_features,
        " features, but tree ",
        bad_feature_tree[1],
        " has ",
        tree_n_features[bad_feature_tree[1]]
      )
    }
  }

  if (
    !is.null(n_features) &&
      identical(forest$margin, "explicit") &&
      isTRUE(forest$sparse)
  ) {
    tree_n_features <- vapply(
      forest$trees,
      function(tree) {
        if (is.null(tree$hyperplanes_ind)) {
          return(NA_integer_)
        }
        if (length(tree$hyperplanes_ind) == 0L) {
          return(0L)
        }
        max(tree$hyperplanes_ind) + 1L
      },
      integer(1)
    )

    missing_hyperplanes <- which(is.na(tree_n_features))
    if (length(missing_hyperplanes) > 0) {
      stop(
        "Explicit sparse forest tree ",
        missing_hyperplanes[1],
        " must contain 'hyperplanes_ind'"
      )
    }

    bad_feature_tree <- which(tree_n_features > n_features)
    if (length(bad_feature_tree) > 0) {
      stop(
        "forest must describe no more than ",
        n_features,
        " features, but tree ",
        bad_feature_tree[1],
        " uses feature ",
        tree_n_features[bad_feature_tree[1]]
      )
    }
  }
}

# reference and query are column-oriented
random_knn_impl <-
  function(
    reference,
    k,
    actual_metric,
    order_by_distance,
    n_threads,
    verbose,
    query = NULL
  ) {
    if (is.null(query)) {
      msg <- "Generating random k-nearest neighbor graph with k = "

      if (is_sparse(reference)) {
        fun <- rnn_sparse_random_knn
        args <-
          list(
            data = reference@x,
            ind = reference@i,
            ptr = reference@p,
            ndim = nrow(reference)
          )
      } else if (is.logical(reference)) {
        fun <- rnn_logical_random_knn
        args <- list(data = reference)
      } else {
        fun <- rnn_random_knn
        args <- list(data = reference)
      }
    } else {
      msg <-
        "Generating random k-nearest neighbor graph from reference with k = "

      if (is_sparse(reference)) {
        fun <- rnn_sparse_random_knn_query
        args <-
          list(
            ref_ind = reference@i,
            ref_ptr = reference@p,
            ref_data = reference@x,
            query_ind = query@i,
            query_ptr = query@p,
            query_data = query@x,
            ndim = nrow(reference)
          )
      } else if (is.logical(reference)) {
        fun <- rnn_logical_random_knn_query
        args <- list(reference = reference, query = query)
      } else {
        fun <- rnn_random_knn_query
        args <- list(reference = reference, query = query)
      }
    }

    args <- lmerge(
      args,
      list(
        nnbrs = k,
        metric = actual_metric,
        order_by_distance = order_by_distance,
        n_threads = n_threads,
        verbose = verbose
      )
    )
    tsmessage(thread_msg(msg, k, n_threads = n_threads))
    res <- do.call(fun, args)
    res
  }
