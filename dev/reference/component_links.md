# Find the closest contacts between components

Find one pair of observations per pair of groups using either supplied
neighbor distances or an exhaustive search of the original observations.
Use
[`component_forest()`](https://jlmelville.github.io/rnndescent/dev/reference/component_forest.md)
to select a minimum set of connecting links.

## Usage

``` r
component_links(
  labels,
  neighbors = NULL,
  data = NULL,
  metric = "euclidean",
  n_threads = 0,
  obs = "R"
)
```

## Arguments

- labels:

  One group label per observation in the original order. Supply the
  `labels` from
  [`knn_components()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_components.md)
  or your own partition, such as the components of a pruned graph.
  Labels can be finite numbers (including zero), character strings or a
  factor, with no missing values.

- neighbors:

  A graph with `idx` and `dist` matrices in the same row order as
  `labels`. Supply exactly one of `neighbors` and `data`.

- data:

  Original observations, as for
  [`brute_force_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/brute_force_knn_query.md).
  Use the same preprocessing and metric as for the graph.

- metric:

  Symmetric distance to use with `data`. Distances must be finite and
  nonnegative.

- n_threads:

  Number of threads for exhaustive distance searches. Zero runs
  serially.

- obs:

  For `data`, whether observations are rows (`"R"`) or columns (`"C"`).

## Value

A data frame ordered by distance with one row per represented unordered
pair of groups. Columns are `from` and `to` (one-based original
observation IDs), `distance` (in the supplied or requested units),
`rank` (position of `to` in the row for `from`, excluding self and
missing entries, or `NA` for exhaustive search), `group_from` and
`group_to` (original labels), and `method` (`"listed"` or
`"exhaustive"`).

## Details

With `neighbors`, only listed contacts are considered. A pair listed in
either direction is eligible. Self entries and missing IDs (zero or
`NA`) are ignored. Distinct observations at zero distance count. To
recover edges lost to filtering, pass the filtered labels together with
the original lists. To join components of the original graph, supply
wider lists or the original data. A missing pair means there was no
listed contact. With approximate lists the best available contact may
differ from the closest pair in the data.

With `data`,
[`brute_force_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/brute_force_knn_query.md)
compares all observations in different groups using single precision and
its usual tie handling. This can require quadratic work. The result has
one row for every pair of groups, which can be large when many
observations are isolated.

Among available contacts at equal distance, prefer the smaller pair of
observation IDs in ascending order, then the lower listed rank, then the
smaller source ID.

## Examples

``` r
# Each row lists itself and its closest neighbor. The third column
# in the wider graph reveals links between the three pairs.
x <- matrix(c(0, 1, 4, 5, 12, 13), ncol = 1)
wide <- brute_force_knn(x, k = 3)
narrow <- truncate_knn(wide, k = 2)
labels <- knn_components(narrow)$labels
component_links(labels, neighbors = narrow) # no crossing edges
#> [1] from       to         distance   rank       group_from group_to   method    
#> <0 rows> (or 0-length row.names)
links <- component_links(labels, neighbors = wide)
component_forest(links, labels)$edges
#>   from to distance rank group_from group_to method
#> 1    2  3        3    2          1        2 listed
#> 2    5  4        7    2          3        2 listed

# Search the original observations for all three pairs of groups.
component_links(labels, data = x)
#>   from to distance rank group_from group_to     method
#> 1    3  2        3   NA          2        1 exhaustive
#> 2    5  4        7   NA          3        2 exhaustive
#> 3    5  2       11   NA          3        1 exhaustive
```
