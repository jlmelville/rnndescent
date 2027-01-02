# Prepare an index for repeated queries

Copy an index into native memory once and pass the returned handle to
[`rnnd_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_query.md)
for repeated queries. Dense numeric indexes support the dense metrics
with an explicit search forest. Dense logical indexes support packed
binary metrics with an implicit search forest. Sparse indexes support
the sparse metrics with either explicit or implicit search forests.

## Usage

``` r
rnnd_prepare(index, search_forest = NULL, compact = FALSE)
```

## Arguments

- index:

  An index from
  [`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md).

- search_forest:

  If `NULL`, use the search forest stored in `index`. Supply a forest
  from
  [`rpf_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_build.md)
  to change the number of trees, leaf size or tree depth without
  rebuilding the graph, or to prepare an index built without trees. Use
  the same reference data in the same order and the same `metric` as the
  index. The forest's `use_alt_metric` setting applies to the search.

- compact:

  If `TRUE`, use an extra 8-bit copy of the reference data to search the
  graph. Available for dense numeric indexes built with
  `metric = "cosine"` and at most 133,144 features. Defaults to `FALSE`.

## Value

A prepared index handle for use in the current R session.

## Details

The handle owns a snapshot of the reference, search graph and forest.
Changes to the original index require a new call to `rnnd_prepare()`.
Garbage collection releases the native memory when the handle is no
longer in use. Unloading the package also releases the snapshot and
invalidates the handle. To use the index in another session, save the
original index and prepare it again after loading it.

If a distance correction affects a saved index, rebuild it from the
original data with
[`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md).
See the upgrade notes in NEWS for Spearman, correlation, Hellinger and
cosine distances. Supplying a new forest leaves the old search graph in
place.

Preparation applies any metric-specific reference preprocessing once.
For dense `"spearmanr"`, the native snapshot stores reference ranks and
queries rank their features once for distance scoring. Dense logical
preparation packs the reference once and packs only the incoming queries
on subsequent calls. By default, traversal uses the same distance
kernels as ordinary queries. Floating-point rounding can differ for
dense numeric indexes and may affect the ordering of near ties.

Consider `compact = TRUE` for repeated batches of cosine queries,
especially at higher recall (for example, `epsilon = 0.2`). Preparing
the extra copy takes time and uses one additional byte per reference
value plus four bytes per observation. For a single batch, the default
is usually faster.

Compact search uses the original data to choose starting neighbors and
recompute cosine distances for the final candidates. It can return
different neighbors. The number of candidates grows with the requested
`k`, so you can reuse one handle for different values of `k`. Check
recall on a sample of your queries as described in
[`rnnd_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_query.md).

## See also

[`rnnd_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_query.md),
[`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md),
[`rpf_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_build.md)

## Examples

``` r
reference <- iris[1:75, 1:4]
query <- iris[76:80, 1:4]
index <- rnnd_build(reference, k = 5)
prepared <- rnnd_prepare(index)
rnnd_query(prepared, query, k = 5)
#> $idx
#>      [,1] [,2] [,3] [,4] [,5]
#> [1,]   66   59   75   52   55
#> [2,]   59   53   55   51   66
#> [3,]   53   55   51   59   57
#> [4,]   64   62   56   74   67
#> [5,]   70   65   68   54   63
#> 
#> $dist
#>           [,1]      [,2]      [,3]      [,4]      [,5]
#> [1,] 0.1414212 0.2449488 0.2645749 0.3162277 0.3162277
#> [2,] 0.3162282 0.3464101 0.3741661 0.4582576 0.5099021
#> [3,] 0.3162279 0.5291503 0.5567767 0.5830953 0.5916078
#> [4,] 0.2449488 0.3316626 0.3741660 0.3872982 0.4123106
#> [5,] 0.4358899 0.4472136 0.6164414 0.6855654 0.7071068
#> 

# Try two search trees on the same graph.
forest <- rpf_build(reference, n_trees = 2, leaf_size = 15)
prepared2 <- rnnd_prepare(index, search_forest = forest)
rnnd_query(prepared2, query, k = 5)
#> $idx
#>      [,1] [,2] [,3] [,4] [,5]
#> [1,]   66   59   75   55   52
#> [2,]   59   53   55   51   66
#> [3,]   53   55   51   59   57
#> [4,]   64   62   56   74   67
#> [5,]   70   65   68   54   63
#> 
#> $dist
#>           [,1]      [,2]      [,3]      [,4]      [,5]
#> [1,] 0.1414212 0.2449488 0.2645749 0.3162277 0.3162277
#> [2,] 0.3162282 0.3464101 0.3741661 0.4582576 0.5099021
#> [3,] 0.3162279 0.5291503 0.5567767 0.5830953 0.5916078
#> [4,] 0.2449488 0.3316626 0.3741660 0.3872982 0.4123106
#> [5,] 0.4358899 0.4472136 0.6164414 0.6855654 0.7071068
#> 

# Prepare once for repeated cosine queries.
cosine_index <- rnnd_build(reference, k = 15, metric = "cosine")
compact <- rnnd_prepare(cosine_index, compact = TRUE)
rnnd_query(compact, query, k = 15, epsilon = 0.2)
#> $idx
#>      [,1] [,2] [,3] [,4] [,5] [,6] [,7] [,8] [,9] [,10] [,11] [,12] [,13] [,14]
#> [1,]   75   72   66   51   70   58   59   53   55    52    68    62    61    65
#> [2,]   61   55   59   54   53   70   75   51   63    68    74    73    72    64
#> [3,]   54   55   64   53   56   73   74   59   60    70    62    52    57    61
#> [4,]   64   60   57   56   62   52   53   55   67    54    74    70    59    71
#> [5,]   66   72   51   75   58   70   65   59   68    53    52    55    61    63
#>      [,15]
#> [1,]    54
#> [2,]    69
#> [3,]    75
#> [4,]    75
#> [5,]    62
#> 
#> $dist
#>              [,1]         [,2]         [,3]         [,4]         [,5]
#> [1,] 3.224611e-05 3.707409e-05 4.965067e-05 0.0000513792 0.0003195405
#> [2,] 4.345179e-05 2.487898e-04 2.667308e-04 0.0003099442 0.0003719330
#> [3,] 2.788901e-04 3.810525e-04 4.308820e-04 0.0005521774 0.0008595586
#> [4,] 2.351999e-04 3.661513e-04 3.966093e-04 0.0004388690 0.0005402565
#> [5,] 6.592870e-04 7.330775e-04 8.556247e-04 0.0009368062 0.0010043383
#>              [,6]         [,7]         [,8]         [,9]        [,10]
#> [1,] 0.0003296137 0.0003834963 0.0004258752 0.0006752610 0.0006768107
#> [2,] 0.0003951788 0.0008370876 0.0009573698 0.0010535121 0.0011062026
#> [3,] 0.0010521412 0.0010647178 0.0011841655 0.0011923909 0.0012387633
#> [4,] 0.0006120801 0.0006312728 0.0008219481 0.0008232594 0.0009937286
#> [5,] 0.0016805530 0.0017096400 0.0018214583 0.0018443465 0.0024465322
#>             [,11]       [,12]       [,13]       [,14]       [,15]
#> [1,] 0.0008574724 0.001186967 0.001248538 0.001384735 0.001446366
#> [2,] 0.0011284947 0.001346350 0.001387954 0.001428545 0.001443088
#> [3,] 0.0013310313 0.001351833 0.001359701 0.001377821 0.001690507
#> [4,] 0.0010312200 0.001265585 0.001336455 0.001515090 0.001571894
#> [5,] 0.0024644136 0.003039956 0.003120661 0.003363609 0.003449559
#> 
```
