# Find connected components of a nearest neighbor graph

Each listed neighbor gives an undirected edge. Observations belong to
the same component if a path of these edges connects them. Use `mask` to
restrict which entries count, for example after mutual neighbor
filtering.

## Usage

``` r
knn_components(graph, mask = NULL)
```

## Arguments

- graph:

  A graph with an `idx` matrix, or the index matrix itself. Rows and
  neighbor IDs must refer to the same observations in the same order.
  IDs start at one. Zero and `NA` mark missing neighbors.

- mask:

  An optional logical matrix with the same dimensions as the index
  matrix. Only entries marked `TRUE` contribute edges.

## Value

A list with `labels` (one component number per observation, numbered
from one in order of first appearance), `sizes` (the number of
observations in each component) and `n_components`.

## Details

Connectivity depends on IDs alone. A self entry is ignored in any
column. Different observations at distance zero can be connected. An
observation with no incoming or outgoing edges forms its own component.
For separate query and reference sets the row IDs have different
meanings.

## See also

[`mutual_mask()`](https://jlmelville.github.io/rnndescent/dev/reference/mutual_mask.md),
[`component_links()`](https://jlmelville.github.io/rnndescent/dev/reference/component_links.md),
[`component_forest()`](https://jlmelville.github.io/rnndescent/dev/reference/component_forest.md)

## Examples

``` r
# The third point lists the second, but the second does not list it.
idx <- matrix(c(2, 1, 2, 5, 4), ncol = 1)
knn_components(idx)
#> $labels
#> [1] 1 1 1 2 2
#> 
#> $sizes
#> [1] 3 2
#> 
#> $n_components
#> [1] 2
#> 
knn_components(idx, mask = mutual_mask(idx))
#> $labels
#> [1] 1 1 2 3 3
#> 
#> $sizes
#> [1] 2 1 2
#> 
#> $n_components
#> [1] 3
#> 
```
