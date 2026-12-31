# For a before/after check on older dqrng, replay the same four draws.
# At the end of paired, separately seeded calls, just compare what follows.
dq_checkpoint <- function(before_seed = NULL) {
  if ("dqrng_get_state" %in% getNamespaceExports("dqrng")) {
    return(getExportedValue("dqrng", "dqrng_get_state")())
  }
  if (!is.null(before_seed)) {
    dqrng::dqset.seed(before_seed)
    on.exit(dqrng::dqset.seed(before_seed))
  }
  dqrng::dqrunif(4L)
}

# Reset both generators so each comparison uses the same query seeds.
seeded_query <- function(index, query, ...) {
  set.seed(291L)
  dqrng::dqset.seed(291L)
  result <- rnnd_query(index, query, k = 6L, ...)
  # pkgload can source helpers outside the global environment's search path.
  list(result = result, rng = globalenv()$.Random.seed, dq = dq_checkpoint())
}
