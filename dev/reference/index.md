# Package index

## Main interface

Find approximate neighbors or build and query an index.

- [`rnnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_knn.md)
  : Find approximate nearest neighbors
- [`rnnd_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_build.md)
  : Build approximate nearest neighbors index and neighbor graph
- [`rnnd_prepare()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_prepare.md)
  : Prepare an index for repeated queries
- [`rnnd_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rnnd_query.md)
  : Query an index for approximate nearest neighbors

## Individual search methods

Find or query neighbors using brute force, k-d trees, random selection,
nearest neighbor descent, or random projection forests.

- [`brute_force_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/brute_force_knn.md)
  : Find exact nearest neighbors by brute force
- [`brute_force_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/brute_force_knn_query.md)
  : Query exact nearest neighbors by brute force
- [`kdtree_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/kdtree_knn.md)
  [`kdtree_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/kdtree_knn.md)
  : Find exact Euclidean neighbors in two or three dimensions
- [`random_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/random_knn.md)
  : Find nearest neighbors by random selection
- [`random_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/random_knn_query.md)
  : Query nearest neighbors by random selection
- [`nnd_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/nnd_knn.md)
  : Find nearest neighbors using nearest neighbor descent
- [`rpf_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_knn.md)
  : Find nearest neighbors using a random projection forest
- [`rpf_build()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_build.md)
  : Create a random projection forest nearest neighbor index
- [`rpf_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_knn_query.md)
  : Query a random projection forest index for nearest neighbors
- [`rpf_filter()`](https://jlmelville.github.io/rnndescent/dev/reference/rpf_filter.md)
  : Keep the best trees in a random projection forest

## Graph search and utilities

Prepare and query search graphs, merge neighbor graphs, and assess their
properties.

- [`prepare_search_graph()`](https://jlmelville.github.io/rnndescent/dev/reference/prepare_search_graph.md)
  : Convert a nearest neighbor graph into a search graph
- [`graph_knn_query()`](https://jlmelville.github.io/rnndescent/dev/reference/graph_knn_query.md)
  : Query a search graph for nearest neighbors
- [`merge_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/merge_knn.md)
  : Merge multiple approximate nearest neighbors graphs
- [`k_occur()`](https://jlmelville.github.io/rnndescent/dev/reference/k_occur.md)
  : Quantify hubness of a nearest neighbor graph
- [`neighbor_overlap()`](https://jlmelville.github.io/rnndescent/dev/reference/neighbor_overlap.md)
  : Overlap between the indices of two nearest neighbor graphs
- [`truncate_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md)
  [`sort_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md)
  [`remove_self_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md)
  [`self_first_knn()`](https://jlmelville.github.io/rnndescent/dev/reference/knn-utilities.md)
  : Manipulate nearest neighbor graphs
- [`mutual_mask()`](https://jlmelville.github.io/rnndescent/dev/reference/mutual_mask.md)
  : Select mutual neighbors and optionally keep a minimum per row
- [`knn_components()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_components.md)
  : Find connected components of a nearest neighbor graph
- [`component_links()`](https://jlmelville.github.io/rnndescent/dev/reference/component_links.md)
  : Find the closest contacts between components
- [`component_forest()`](https://jlmelville.github.io/rnndescent/dev/reference/component_forest.md)
  : Select a minimum spanning forest of component links
- [`knn_to_sparse()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_to_sparse.md)
  : Convert a neighbor graph to a sparse matrix
- [`knn_distances()`](https://jlmelville.github.io/rnndescent/dev/reference/knn_distances.md)
  : Calculate distances for fixed neighbor indices
