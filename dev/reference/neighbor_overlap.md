# Overlap between the indices of two nearest neighbor graphs

Calculates the mean fraction of neighbors shared by the two graphs. Use
this to measure the accuracy of an approximate graph against exact
neighbors or to compare two approximate graphs.

## Usage

``` r
neighbor_overlap(idx1, idx2, k = NULL, ret_vec = FALSE)
```

## Arguments

- idx1:

  Indices of a nearest neighbor graph, i.e. a matrix of nearest neighbor
  indices. Can also be a list containing an `idx` element.

- idx2:

  Indices of a nearest neighbor graph, i.e. a matrix of nearest neighbor
  indices. Can also be a list containing an `idx` element. This is
  considered to be the ground truth.

- k:

  A positive integer no larger than the number of columns in either
  index matrix. If `NULL`, use the smaller column count.

- ret_vec:

  If `TRUE`, also return a vector containing the per-item overlap.

## Value

The mean overlap between `idx1` and `idx2`. If `ret_vec = TRUE`, return
a list with the mean (`mean`) and the per-row values (`overlaps`). For
zero rows, the mean is `NaN` and the vector of overlaps is empty.

## Details

The graph format is the same as that returned by e.g.
[`nnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/nnd_knn.md)
and should be of dimensions n by k, where n is the number of points and
k is the number of neighbors. If you pass a neighbor graph directly, the
index matrix will be extracted if present. If the two graphs have
different numbers of neighbors, then the smaller number of neighbors is
used by default.

For each row, the overlap is the number of distinct neighbors shared in
the first `k` columns divided by `k`. Zero marks a missing neighbor and
never counts as a match. For example, a row with two distinct neighbors
and two zeros has overlap 0.5 with itself at `k = 4`.

## Examples

``` r
set.seed(1337)
# Generate two random neighbor graphs for iris
iris_rnn1 <- random_knn(iris, k = 15)
iris_rnn2 <- random_knn(iris, k = 15)

# Overlap between the two graphs
mean_overlap <- neighbor_overlap(iris_rnn1, iris_rnn2)

# Also get a vector of per-item overlap
overlap_res <- neighbor_overlap(iris_rnn1, iris_rnn2, ret_vec = TRUE)
summary(overlap_res$overlaps)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#> 0.00000 0.06667 0.06667 0.09822 0.13333 0.33333 
```
