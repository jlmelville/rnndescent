#' Find connected components of a nearest neighbor graph
#'
#' Each listed neighbor gives an undirected edge. Observations belong to the
#' same component if a path of these edges connects them. Use `mask` to
#' restrict which entries count, for example after mutual neighbor filtering.
#'
#' @param graph A graph with an `idx` matrix, or the index matrix itself. Rows
#'   and neighbor IDs must refer to the same observations in the same order.
#'   IDs start at one. Zero and `NA` mark missing neighbors.
#' @param mask An optional logical matrix with the same dimensions as the
#'   index matrix. Only entries marked `TRUE` contribute edges.
#' @details Connectivity depends on IDs alone. A self entry is ignored in
#'   any column. Different observations at distance zero can be connected.
#'   An observation with no incoming or outgoing edges forms its own component.
#'   For separate query and reference sets the row IDs have different meanings.
#' @return A list with `labels` (one component number per observation, numbered
#'   from one in order of first appearance), `sizes` (the number of observations
#'   in each component) and `n_components`.
#' @seealso [mutual_mask()], [component_links()], [component_forest()]
#' @examples
#' # The third point lists the second, but the second does not list it.
#' idx <- matrix(c(2, 1, 2, 5, 4), ncol = 1)
#' knn_components(idx)
#' knn_components(idx, mask = mutual_mask(idx))
#' @export
knn_components <- function(graph, mask = NULL) {
  idx <- component_indices(graph)
  n <- nrow(idx)
  present <- nonself_entries(idx, n)
  if (!is.null(mask)) {
    if (!is.logical(mask) || !identical(dim(mask), dim(idx)) || anyNA(mask)) {
      stop(
        "'mask' must be a logical matrix matching 'idx' with no missing values"
      )
    }
    present <- present & mask
  }
  pos <- which(present)
  from <- (pos - 1L) %% n + 1L
  component_summary(join_components(n, from, idx[pos])$labels)
}

#' Select mutual neighbors and optionally keep a minimum per row
#'
#' Keep a neighbor when the two observations list each other. Optionally
#' restore entries for observations with too few mutual neighbors.
#'
#' @inheritParams knn_components
#' @param min_neighbors Minimum number of outgoing nonself neighbors to
#'   retain per row, where available. Zero selects only reciprocal entries.
#' @details After selecting all reciprocal entries, each deficient row takes
#'   its remaining neighbors in column order. Supply the graph in rank order
#'   or use [sort_knn()] first. A short row keeps all available neighbors.
#'   Each nonself ID must occur at most once per row.
#'
#'   Restoring one entry leaves the reverse entry unchanged, so the result
#'   may include one-way edges. Even a graph with many neighbors in every
#'   row can be disconnected. Use [knn_components()] to check connectivity.
#' @return A logical matrix aligned with the input indices. Self entries
#'   and missing neighbors are always `FALSE`.
#' @seealso [component_links()] for recovering connections lost to filtering.
#' @examples
#' idx <- rbind(c(2, 3), c(1, 3), c(4, 2), c(3, 2))
#' mutual_mask(idx)
#' mutual_mask(idx, min_neighbors = 2)
#' @export
mutual_mask <- function(graph, min_neighbors = 0L) {
  idx <- component_indices(graph)
  minimum <- check_count(
    min_neighbors,
    "min_neighbors",
    min = 0L,
    max = .Machine$integer.max
  )
  n <- nrow(idx)
  present <- nonself_entries(idx, n)
  pos <- which(present)
  from <- (pos - 1L) %% n + 1L
  to <- idx[pos]
  # A pattern matrix records only the existence of each directed edge.
  edges <- Matrix::sparseMatrix(i = from, j = to, dims = c(n, n))
  if (length(edges@i) != length(pos)) {
    stop("A nonself neighbor ID occurs more than once in a row")
  }
  keep <- matrix(FALSE, n, ncol(idx), dimnames = dimnames(idx))
  keep[pos] <- edges[cbind(to, from)]
  if (minimum > 0L) {
    need <- minimum - rowSums(keep)
    for (j in seq_len(ncol(idx))) {
      if (all(need <= 0L)) {
        break
      }
      take <- need > 0L & present[, j] & !keep[, j]
      keep[take, j] <- TRUE
      need <- need - take
    }
  }
  keep
}

# Works on a column or an entire matrix in column-major order.
nonself_entries <- function(idx, n) {
  idx != 0L & idx != seq_len(n)
}

component_indices <- function(graph) {
  idx <- if (is.list(graph)) graph[["idx"]] else graph
  if (!is.matrix(idx) || !is.numeric(idx) || !nrow(idx)) {
    stop("Expected a numeric neighbor index matrix with at least one row")
  }
  if (anyNA(idx)) {
    idx[is.na(idx)] <- 0L
  }
  check_candidate_indices(idx, nrow(idx), "Graph")
  idx
}

component_summary <- function(labels) {
  sizes <- tabulate(labels)
  list(labels = labels, sizes = sizes, n_components = length(sizes))
}

# Join by size, retaining the edges that joined previously separate groups.
# When the caller orders edges by distance this is Kruskal's algorithm.
join_components <- function(n, from, to) {
  parent <- seq_len(n)
  size <- rep.int(1L, n)
  keep <- integer(n - 1L)
  used <- 0L
  for (i in seq_along(from)) {
    a <- from[i]
    b <- to[i]
    while (parent[a] != a) {
      a <- parent[a]
    }
    while (parent[b] != b) {
      b <- parent[b]
    }
    if (a == b) {
      next
    }
    if (size[a] < size[b]) {
      tmp <- a
      a <- b
      b <- tmp
    }
    parent[b] <- a
    size[a] <- size[a] + size[b]
    used <- used + 1L
    keep[used] <- i
    if (used == n - 1L) {
      break
    }
  }
  while (any(parent != parent[parent])) {
    parent <- parent[parent]
  }
  list(labels = match(parent, unique(parent)), keep = keep[seq_len(used)])
}

#' Find the closest contacts between components
#'
#' Find one pair of observations per pair of groups using either supplied
#' neighbor distances or an exhaustive search of the original observations.
#' Use [component_forest()] to select a minimum set of connecting links.
#'
#' @param labels One group label per observation in the original order.
#'   Supply the `labels` from [knn_components()] or your own partition,
#'   such as the components of a pruned graph. Labels can be finite numbers
#'   (including zero), character strings or a factor, with no missing values.
#' @param neighbors A graph with `idx` and `dist` matrices in the same row
#'   order as `labels`. Supply exactly one of `neighbors` and `data`.
#' @param data Original observations, as for [brute_force_knn_query()].
#'   Use the same preprocessing and metric as for the graph.
#' @param metric Symmetric distance to use with `data`. Distances must be
#'   finite and nonnegative.
#' @param n_threads Number of threads for exhaustive distance searches.
#'   Zero runs serially.
#' @param obs For `data`, whether observations are rows (`"R"`) or columns
#'   (`"C"`).
#'
#' @details With `neighbors`, only listed contacts are considered. A pair
#'   listed in either direction is eligible. Self entries and missing IDs
#'   (zero or `NA`) are ignored. Distinct observations at zero distance count.
#'   To recover edges lost to filtering, pass the filtered labels together
#'   with the original lists. To join components of the original graph,
#'   supply wider lists or the original data. A missing pair means there
#'   was no listed contact. With approximate lists the best available
#'   contact may differ from the closest pair in the data.
#'
#'   With `data`, [brute_force_knn_query()] compares all observations in
#'   different groups using single precision and its usual tie handling.
#'   This can require quadratic work. The result has one row for every pair
#'   of groups, which can be large when many observations are isolated.
#'
#'   Among available contacts at equal distance, prefer the smaller pair of
#'   observation IDs in ascending order, then the lower listed rank, then
#'   the smaller source ID.
#'
#' @return A data frame ordered by distance with one row per represented
#'   unordered pair of groups. Columns are `from` and `to` (one-based original
#'   observation IDs), `distance` (in the supplied or requested units),
#'   `rank` (position of `to` in the row for `from`, excluding self and missing
#'   entries, or `NA` for exhaustive search), `group_from` and `group_to`
#'   (original labels), and `method` (`"listed"` or `"exhaustive"`).
#' @examples
#' # Each row lists itself and its closest neighbor. The third column
#' # in the wider graph reveals links between the three pairs.
#' x <- matrix(c(0, 1, 4, 5, 12, 13), ncol = 1)
#' wide <- brute_force_knn(x, k = 3)
#' narrow <- truncate_knn(wide, k = 2)
#' labels <- knn_components(narrow)$labels
#' component_links(labels, neighbors = narrow) # no crossing edges
#' links <- component_links(labels, neighbors = wide)
#' component_forest(links, labels)$edges
#'
#' # Search the original observations for all three pairs of groups.
#' component_links(labels, data = x)
#' @export
component_links <- function(
  labels,
  neighbors = NULL,
  data = NULL,
  metric = "euclidean",
  n_threads = 0,
  obs = "R"
) {
  group <- component_ids(labels)
  if (is.null(neighbors) == is.null(data)) {
    stop("Supply exactly one of 'neighbors' and 'data'")
  }
  if (!is.null(neighbors)) {
    if (!missing(metric) || !missing(n_threads) || !missing(obs)) {
      stop("'metric', 'n_threads' and 'obs' apply only to 'data'")
    }
    links <- listed_links(group, neighbors)
    method <- "listed"
  } else {
    obs <- match.arg(toupper(obs), c("R", "C"))
    n_threads <- check_n_threads(n_threads)
    links <- exhaustive_links(group, data, metric, n_threads, obs)
    method <- "exhaustive"
  }
  if (is.null(links)) {
    links <- data.frame(
      from = integer(),
      to = integer(),
      distance = numeric(),
      rank = integer()
    )
  }
  links$group_from <- labels[links$from]
  links$group_to <- labels[links$to]
  links$method <- rep.int(method, nrow(links))
  links <- links[link_order(links), , drop = FALSE]
  rownames(links) <- NULL
  links
}

component_ids <- function(labels) {
  if (
    !length(labels) ||
      !is.null(dim(labels)) ||
      anyNA(labels) ||
      !(is.character(labels) ||
        is.factor(labels) ||
        (is.numeric(labels) && all(is.finite(labels))))
  ) {
    stop(
      "Supply a nonmissing numeric, character or factor label for each observation"
    )
  }
  match(labels, unique(labels))
}

link_order <- function(links) {
  order(
    links$distance,
    pmin(links$from, links$to),
    pmax(links$from, links$to),
    links$rank,
    links$from,
    method = "radix"
  )
}

check_link_distances <- function(d) {
  if (!is.numeric(d) || any(!is.finite(d)) || any(d < 0)) {
    stop("Link distances must be finite and nonnegative")
  }
}

listed_links <- function(group, neighbors) {
  neighbors <- knn_matrices(neighbors)
  idx <- component_indices(neighbors)
  n <- length(group)
  if (nrow(idx) != n) {
    stop("'neighbors' must have one row per label")
  }
  # Scan columns so that only crossing entries become candidate links.
  rank <- integer(n)
  candidates <- vector("list", ncol(idx))
  for (j in seq_len(ncol(idx))) {
    to <- idx[, j]
    present <- nonself_entries(to, n)
    rank <- rank + present
    from <- which(present)
    from <- from[group[from] != group[to[from]]]
    if (length(from)) {
      candidates[[j]] <- data.frame(
        from = from,
        to = as.integer(to[from]),
        distance = neighbors$dist[from, j],
        rank = rank[from]
      )
    }
  }
  links <- do.call(rbind, candidates)
  if (is.null(links)) {
    return(NULL)
  }
  check_link_distances(links$distance)
  a <- group[links$from]
  b <- group[links$to]
  pair <- paste(pmin(a, b), pmax(a, b))
  i <- link_order(links)
  links[i[!duplicated(pair[i])], , drop = FALSE]
}

exhaustive_links <- function(group, data, metric, n_threads, obs) {
  if (!is.matrix(data) && !is.data.frame(data) && !is_sparse(data)) {
    stop("'data' must be a matrix or data frame")
  }
  x <- x2m(data, obs)
  if (!is_sparse(x) && !is.numeric(x) && !is.logical(x)) {
    stop("'data' must contain numeric or logical features")
  }
  if (obs == "R") {
    x <- Matrix::t(x)
  }
  if (ncol(x) != length(group)) {
    stop("'data' must contain one observation per label")
  }
  # Query all remaining groups against each reference group once. Starting
  # with the largest reference minimizes the total number of query rows.
  sets <- split(seq_along(group), group)
  sets <- sets[order(lengths(sets), decreasing = TRUE)]
  candidates <- vector("list", length(sets) - 1L)
  for (i in seq_along(candidates)) {
    ref <- sets[[i]]
    query <- unlist(sets[-seq_len(i)], use.names = FALSE)
    nn <- brute_force_knn_query(
      x[, query, drop = FALSE],
      x[, ref, drop = FALSE],
      k = 1L,
      metric = metric,
      n_threads = n_threads,
      obs = "C"
    )
    check_link_distances(nn$dist)
    if (anyNA(nn$idx) || any(nn$idx == 0L)) {
      stop("No neighbor returned for a cross-component search")
    }
    links <- data.frame(
      from = query,
      to = ref[nn$idx[, 1L]],
      distance = nn$dist[, 1L],
      rank = NA_integer_
    )
    ord <- link_order(links)
    best <- ord[!duplicated(group[query[ord]])]
    candidates[[i]] <- links[best, , drop = FALSE]
  }
  do.call(rbind, candidates)
}

#' Select a minimum spanning forest of component links
#'
#' Connect as many groups as the supplied links allow while minimizing the
#' total distance of the selected links. The input graph stays unchanged.
#'
#' @param links A data frame from [component_links()], or a subset of its rows.
#' @param labels The observation labels used to create `links`. These identify
#'   all groups, even those with no candidate links.
#' @details Kruskal's algorithm considers links in order of increasing distance
#'   and skips links that would form a cycle. Ties follow [component_links()].
#'   If the candidates connect all groups, the result is a tree. Otherwise
#'   the forest reports which groups remain separate. The minimum is relative
#'   to the supplied links.
#'
#'   To restore connectivity lost to filtering, label the filtered graph and
#'   find links in the original neighbor lists. This recovers the original
#'   components with the fewest additions, without computing new distances.
#'   Connecting different original components requires additional information.
#' @return A list with `edges` (selected rows of `links`) and the resulting
#'   `labels`, `sizes` and `n_components` as in [knn_components()]. The new
#'   labels refer to the original observations.
#' @examples
#' # A one-way link between two pairs is lost under mutual filtering.
#' graph <- list(
#'   idx = rbind(c(2, 0), c(1, 3), c(4, 0), c(3, 0)),
#'   dist = rbind(c(1, NA), c(1, 3), c(1, NA), c(1, NA))
#' )
#' groups <- knn_components(graph, mask = mutual_mask(graph))
#' links <- component_links(groups$labels, neighbors = graph)
#' forest <- component_forest(links, groups$labels)
#' forest$edges
#' forest$n_components
#' @export
component_forest <- function(links, labels) {
  group <- component_ids(labels)
  fields <- c("from", "to", "distance", "rank", "group_from", "group_to")
  if (!is.data.frame(links) || !all(fields %in% names(links))) {
    stop("'links' must be a data frame from component_links()")
  }
  ids <- c(links$from, links$to)
  if (
    !is.numeric(ids) ||
      any(!is.finite(ids)) ||
      any(ids < 1L | ids > length(group) | ids != floor(ids)) ||
      !isTRUE(all(
        labels[links$from] == links$group_from &
          labels[links$to] == links$group_to
      ))
  ) {
    stop("Link endpoints must match the supplied labels")
  }
  check_link_distances(links$distance)
  i <- link_order(links)
  forest <- join_components(
    max(group),
    group[links$from[i]],
    group[links$to[i]]
  )
  c(
    list(edges = links[i[forest$keep], , drop = FALSE]),
    component_summary(forest$labels[group])
  )
}
