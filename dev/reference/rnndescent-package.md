# rnndescent: Nearest Neighbor Descent Method for Approximate Nearest Neighbors

The Nearest Neighbor Descent method for finding approximate nearest
neighbors by Dong and co-workers (2011)
[doi:10.1145/1963405.1963487](https://doi.org/10.1145/1963405.1963487) .
Based on the 'Python' package 'PyNNDescent'
<https://github.com/lmcinnes/pynndescent>.

## Details

The rnndescent package provides functions to create approximate nearest
neighbors using the Nearest Neighbor Descent (Dong and co-workers, 2011)
and Random Projection Tree (Dasgupta and Freund, 2008) methods. In
comparison to other packages, it offers more metrics and can be used
with sparse matrices. For querying new data, it uses graph
diversification methods (Harwood and Drummond, 2016) and back-tracking
(Iwasaki and Miyazaki, 2018) to improve the search performance. The
package also provides functions to diagnose hubness in nearest neighbor
results (Radovanovic and co-workers, 2010).

This library is based heavily on the 'PyNNDescent' Python library.

General resources:

- Website for the 'rnndescent' package:
  <https://github.com/jlmelville/rnndescent>

- Documentation for the 'rnndescent' package:
  <https://jlmelville.github.io/rnndescent/>

- Website of the 'PyNNDescent' package:
  <https://github.com/lmcinnes/pynndescent>

The following functions provide the main interface to the package, with
useful defaults:

- Find the approximate nearest neighbors:
  [`rnnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_knn.md)

- Create a search index and query new neighbors:
  [`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md).

- Query new neighbors (or refine an existing knn graph):
  [`rnnd_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_query.md).

Use these functions to explore the structure of the graphs and check the
accuracy of the approximation.

- Find exact neighbors by scanning all points with
  [`brute_force_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/brute_force_knn.md)
  or
  [`brute_force_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/brute_force_knn_query.md).

- Find exact Euclidean neighbors in two or three dimensions with
  [`kdtree_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/kdtree_knn.md)
  or
  [`kdtree_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/kdtree_knn.md).

- Select reciprocal neighbors with
  [`mutual_mask()`](https://jlmelville.github.io/rnndescent/dev/reference/mutual_mask.md)
  and identify connected groups with
  [`knn_components()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_components.md).

- Find contacts between groups with
  [`component_links()`](https://jlmelville.github.io/rnndescent/dev/reference/component_links.md)
  and select connecting edges with
  [`component_forest()`](https://jlmelville.github.io/rnndescent/dev/reference/component_forest.md).

- Merging graphs:
  [`merge_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/merge_knn.md).

- Hubness:
  [`k_occur()`](https://jlmelville.github.io/rnndescent/dev/reference/k_occur.md).

- Overlap/accuracy of two neighbor graphs:
  [`neighbor_overlap()`](https://jlmelville.github.io/rnndescent/dev/reference/neighbor_overlap.md).

Some lower-level functions are also available if you want more control
than the `rnnd_*` functions provide:

- Find approximate nearest neighbors:
  [`rpf_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_knn.md),
  [`nnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/nnd_knn.md).

- Generating random neighbors:
  [`random_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/random_knn.md),
  [`random_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/random_knn_query.md).

- Building an index:
  [`rpf_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_build.md),
  [`rpf_filter()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_filter.md).

- Querying an index for new data:
  [`rpf_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_knn_query.md),
  [`prepare_search_graph()`](https://jlmelville.github.io/rnndescent/dev/reference/prepare_search_graph.md),
  [`graph_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/graph_knn_query.md).

## References

Dasgupta, S., & Freund, Y. (2008, May). Random projection trees and low
dimensional manifolds. In *Proceedings of the fortieth annual ACM
symposium on Theory of computing* (pp. 537-546).
[doi:10.1145/1374376.1374452](https://doi.org/10.1145/1374376.1374452) .

Dong, W., Moses, C., & Li, K. (2011, March). Efficient k-nearest
neighbor graph construction for generic similarity measures. In
*Proceedings of the 20th international conference on World Wide Web*
(pp. 577-586). ACM.
[doi:10.1145/1963405.1963487](https://doi.org/10.1145/1963405.1963487) .

Harwood, B., & Drummond, T. (2016). Fanng: Fast approximate nearest
neighbour graphs. In *Proceedings of the IEEE Conference on Computer
Vision and Pattern Recognition* (pp. 5713-5722).

Radovanovic, M., Nanopoulos, A., & Ivanovic, M. (2010). Hubs in space:
Popular nearest neighbors in high-dimensional data. *Journal of Machine
Learning Research*, *11*, 2487-2531.
<https://www.jmlr.org/papers/v11/radovanovic10a.html>

Iwasaki, M., & Miyazaki, D. (2018). Optimization of indexing based on
k-nearest neighbor graph for proximity search in high-dimensional data.
*arXiv preprint* *arXiv:1810.07355*. <https://arxiv.org/abs/1810.07355>

## See also

Useful links:

- <https://jlmelville.github.io/rnndescent/>

- <https://github.com/jlmelville/rnndescent>

- Report bugs at <https://github.com/jlmelville/rnndescent/issues>

## Author

**Maintainer**: James Melville <jlmelville@gmail.com> \[copyright
holder\]

Authors:

- James Melville <jlmelville@gmail.com> \[copyright holder\]

Other contributors:

- Vitalie Spinu \[contributor\]

- Ralf Stubner \[contributor\]
