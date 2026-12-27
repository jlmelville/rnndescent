# Select mutual neighbors and optionally keep a minimum per row

Keep a neighbor when the two observations list each other. Optionally
restore entries for observations with too few mutual neighbors.

## Usage

``` r
mutual_mask(graph, min_neighbors = 0L)
```

## Arguments

- graph:

  A graph with an `idx` matrix, or the index matrix itself. Rows and
  neighbor IDs must refer to the same observations in the same order.
  IDs start at one. Zero and `NA` mark missing neighbors.

- min_neighbors:

  Minimum number of outgoing nonself neighbors to retain per row, where
  available. Zero selects only reciprocal entries.

## Value

A logical matrix aligned with the input indices. Self entries and
missing neighbors are always `FALSE`.

## Details

After selecting all reciprocal entries, each deficient row takes its
remaining neighbors in column order. Supply the graph in rank order or
use
[`sort_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md)
first. A short row keeps all available neighbors. Each nonself ID must
occur at most once per row.

Restoring one entry leaves the reverse entry unchanged, so the result
may include one-way edges. Even a graph with many neighbors in every row
can be disconnected. Use
[`knn_components()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_components.md)
to check connectivity.

## See also

[`component_links()`](https://jlmelville.github.io/rnndescent/dev/reference/component_links.md)
for recovering connections lost to filtering.

## Examples

``` r
idx <- rbind(c(2, 3), c(1, 3), c(4, 2), c(3, 2))
mutual_mask(idx)
#>      [,1]  [,2]
#> [1,] TRUE FALSE
#> [2,] TRUE  TRUE
#> [3,] TRUE  TRUE
#> [4,] TRUE FALSE
mutual_mask(idx, min_neighbors = 2)
#>      [,1] [,2]
#> [1,] TRUE TRUE
#> [2,] TRUE TRUE
#> [3,] TRUE TRUE
#> [4,] TRUE TRUE
```
