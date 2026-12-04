
# Link Prediction – Design Explanation and Test Cases

Files: `link_prediction.py` (code), `test_link_prediction.py` (tests).
Run the program with `python link_prediction.py 20` (or without the number to be asked for K), and the tests with `python test_link_prediction.py`.

## 1. Problem summary

The network is an undirected graph G(V, E) with 327 nodes and 5,818 edges. U is the set of all possible edges, so U − E is the set of non-existent edges. Each non-edge gets a score and the K highest-scoring ones are reported. Two scores are used: Jaccard's coefficient and Katz's score with β = 0.1 for path lengths 2 to 6. No graph libraries are allowed.

## 2. Design overview

The program is a short pipeline of small functions:

1. `load_graph` reads the file and builds adjacency lists.
2. `jaccard_scores` and `katz_scores` each return a list of `(i, j, score)` for every non-edge.
3. `top_k` sorts by non-increasing score and keeps K entries.
4. `write_top_k` writes `node1 node2 score` lines to `Jaccard.txt` and `Katz.txt`.

Each function does one job and takes plain Python lists as input, so each can be tested alone. The `main` function only connects them.

## 3. Data structures

- **Edge set.** While reading, each edge is stored as `(min, max)` in a Python set. This removes duplicate and reversed edges automatically, and self-loops are skipped.
- **Index map.** Node ids from the file are mapped to indices 0..n−1, so lists can be used instead of dictionaries.
- **Adjacency lists.** `adj[i]` is the list of neighbours of node i. This is the required storage format, and memory use is O(|V| + |E|).
- **Neighbour sets.** Inside the scoring functions, `set(adj[i])` gives fast membership tests (is this pair already an edge?) and fast intersection and union for Jaccard.

## 4. Algorithms

### 4.1 Jaccard's coefficient

For each pair i < j that is not an edge, JC = |Γ(i) ∩ Γ(j)| / |Γ(i) ∪ Γ(j)|. If both nodes have no neighbours the union is empty, so the score is defined as 0 to avoid division by zero. Time is O(n² · d), where d is the average degree.

### 4.2 Katz score

For every source node s the code expands outward level by level, in the style of BFS. `cur[u]` holds the number of walks of length l from s to u. To get the next level, each node passes its count to all its neighbours. For every l from 2 to 6 the term β^l · count is added to the score of each target node. The source is processed once and gives scores for all targets, so the cost is O(n · L · |E|), about 23 million basic steps for this graph.

**Walks versus simple paths.** The count at level l is the number of walks of length l, which equals the entry (A^l)[s][t] of the adjacency matrix power. This is the standard Katz definition. A walk may revisit a node, while a simple path may not. Counting only simple paths of length up to 6 needs a depth-first enumeration, which is far too slow in Python for a graph with average degree about 35. If the instructor needs strict simple paths, a DFS version can replace `katz_scores` without changing the rest of the program.

## 5. Ranking and output

Edges are sorted by score from highest to lowest. Ties are broken by node ids, so the output is the same on every run. If K is larger than the number of non-edges, all non-edges are written. Scores are printed with 6 decimal places.

## 6. Test cases

All 23 tests use Python's built-in `unittest`, and all pass.

### Graph loading

| Test | What it checks |
|---|---|
| basic_counts | 2 edges give 3 nodes and edge count 2 |
| weight_is_ignored | Different weights give the same graph |
| self_loops_removed | A line `1 1 1` is dropped |
| duplicate_and_reversed_edges_removed | `1 2`, `2 1`, `1 2` count as one edge |
| blank_lines_skipped | Empty lines do not break loading |
| adjacency_is_symmetric_and_degree_sum | If v is in adj[u] then u is in adj[v], and total degree = 2·\|E\| |

### Jaccard

| Test | Expected result |
|---|---|
| path_graph_known_value | Path 1-2-3: non-edge (1,3) scores 1.0 |
| partial_overlap | Common 1, union 3, score 1/3 |
| no_common_neighbours_gives_zero | Score 0.0 |
| only_non_edges_scored | Complete graph gives an empty list |
| non_edge_count | Number of results = n(n−1)/2 − \|E\| |
| scores_between_0_and_1 | Every score lies in [0, 1] on a random graph |

### Katz

| Test | Expected result |
|---|---|
| path_graph_known_value | Path 1-2-3: 0.1²·1 + 0.1⁴·2 + 0.1⁶·4 = 0.010204 |
| disconnected_pair_scores_zero | No walk exists, score 0.0 |
| length_two_term_equals_common_neighbours | With l = 2 only, score = β² × number of common neighbours |
| matches_matrix_power_reference | Results agree with an independent matrix-power calculation on a random graph |
| more_paths_means_higher_score | A pair with more connecting routes scores higher |

### Ranking and output

| Test | Expected result |
|---|---|
| sorted_non_increasing | Scores come out highest first |
| top_k_limits_length | Only K entries are kept |
| k_larger_than_available | All entries are returned, no error |
| k_zero | Empty result |
| ties_broken_by_node_ids | Equal scores are ordered by node ids |
| output_file_format | Lines look like `10 20 0.500000` using original node ids |

## 7. How to verify on the real dataset

1. Run the program and check that it prints `Nodes: 327 Edges: 5818`.
2. Check that `Jaccard.txt` and `Katz.txt` each have K lines.
3. Check that scores never increase going down a file.
4. Check that no listed pair appears as an edge in `contact-high-school-proj-graph.txt`.
