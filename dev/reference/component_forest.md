# Select a minimum spanning forest of component links

Connect as many groups as the supplied links allow while minimizing the
total distance of the selected links. The input graph stays unchanged.

## Usage

``` r
component_forest(links, labels)
```

## Arguments

- links:

  A data frame from
  [`component_links()`](https://jlmelville.github.io/rnndescent/dev/reference/component_links.md),
  or a subset of its rows.

- labels:

  The observation labels used to create `links`. These identify all
  groups, even those with no candidate links.

## Value

A list with `edges` (selected rows of `links`) and the resulting
`labels`, `sizes` and `n_components` as in
[`knn_components()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_components.md).
The new labels refer to the original observations.

## Details

Kruskal's algorithm considers links in order of increasing distance and
skips links that would form a cycle. Ties follow
[`component_links()`](https://jlmelville.github.io/rnndescent/dev/reference/component_links.md).
If the candidates connect all groups, the result is a tree. Otherwise
the forest reports which groups remain separate. The minimum is relative
to the supplied links.

To restore connectivity lost to filtering, label the filtered graph and
find links in the original neighbor lists. This recovers the original
components with the fewest additions, without computing new distances.
Connecting different original components requires additional
information.

## Examples

``` r
# A one-way link between two pairs is lost under mutual filtering.
graph <- list(
  idx = rbind(c(2, 0), c(1, 3), c(4, 0), c(3, 0)),
  dist = rbind(c(1, NA), c(1, 3), c(1, NA), c(1, NA))
)
groups <- knn_components(graph, mask = mutual_mask(graph))
links <- component_links(groups$labels, neighbors = graph)
forest <- component_forest(links, groups$labels)
forest$edges
#>   from to distance rank group_from group_to method
#> 1    2  3        3    2          1        2 listed
forest$n_components
#> [1] 1
```
