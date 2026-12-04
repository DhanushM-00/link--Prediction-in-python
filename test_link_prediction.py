"""Test cases for link_prediction.py   Run: python test_link_prediction.py"""
import os
import random
import tempfile
import unittest

import link_prediction as lp


def make_graph(edge_list):
    """Write edges to a temp file and load them with load_graph."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for line in edge_list:
            f.write(line + "\n")
        name = f.name
    try:
        return lp.load_graph(name)
    finally:
        os.remove(name)


def matrix_power_katz(adj, beta, min_l, max_l):
    """Independent reference: Katz from matrix powers of the adjacency matrix."""
    n = len(adj)
    A = [[0] * n for _ in range(n)]
    for u in range(n):
        for v in adj[u]:
            A[u][v] = 1
    P = [row[:] for row in A]                    # A^1
    total = [[0.0] * n for _ in range(n)]
    for l in range(2, max_l + 1):
        P = [[sum(P[i][k] * A[k][j] for k in range(n)) for j in range(n)]
             for i in range(n)]
        if l >= min_l:
            for i in range(n):
                for j in range(n):
                    total[i][j] += beta ** l * P[i][j]
    return total


class TestLoadGraph(unittest.TestCase):
    def test_basic_counts(self):
        nodes, adj, m = make_graph(["1 2 1", "2 3 1"])
        self.assertEqual(nodes, [1, 2, 3])
        self.assertEqual(m, 2)

    def test_weight_is_ignored(self):
        _, _, m1 = make_graph(["1 2 1", "2 3 1"])
        _, _, m2 = make_graph(["1 2 99", "2 3 5"])
        self.assertEqual(m1, m2)

    def test_self_loops_removed(self):
        _, _, m = make_graph(["1 1 1", "1 2 1"])
        self.assertEqual(m, 1)

    def test_duplicate_and_reversed_edges_removed(self):
        _, adj, m = make_graph(["1 2 1", "2 1 1", "1 2 4"])
        self.assertEqual(m, 1)
        self.assertEqual(adj[0], [1])

    def test_blank_lines_skipped(self):
        _, _, m = make_graph(["1 2 1", "", "   ", "2 3 1"])
        self.assertEqual(m, 2)

    def test_adjacency_is_symmetric_and_degree_sum(self):
        nodes, adj, m = make_graph(["1 2 1", "1 3 1", "3 4 1", "2 4 1"])
        for u in range(len(adj)):
            for v in adj[u]:
                self.assertIn(u, adj[v])
        self.assertEqual(sum(len(a) for a in adj), 2 * m)


class TestJaccard(unittest.TestCase):
    def test_path_graph_known_value(self):
        # 1-2-3 : non-edge (1,3), common {2}, union {2}  -> 1.0
        _, adj, _ = make_graph(["1 2 1", "2 3 1"])
        res = lp.jaccard_scores(adj)
        self.assertEqual(res, [(0, 2, 1.0)])

    def test_partial_overlap(self):
        # 1:{3,4}  2:{3,5}  common {3}, union {3,4,5} -> 1/3
        nodes, adj, _ = make_graph(["1 3 1", "1 4 1", "2 3 1", "2 5 1"])
        d = {(nodes[i], nodes[j]): s for i, j, s in lp.jaccard_scores(adj)}
        self.assertAlmostEqual(d[(1, 2)], 1 / 3)

    def test_no_common_neighbours_gives_zero(self):
        nodes, adj, _ = make_graph(["1 2 1", "3 4 1"])
        d = {(nodes[i], nodes[j]): s for i, j, s in lp.jaccard_scores(adj)}
        self.assertEqual(d[(1, 3)], 0.0)

    def test_only_non_edges_scored(self):
        # complete graph on 3 nodes has no non-edges
        _, adj, _ = make_graph(["1 2 1", "1 3 1", "2 3 1"])
        self.assertEqual(lp.jaccard_scores(adj), [])

    def test_non_edge_count(self):
        nodes, adj, m = make_graph(["1 2 1", "2 3 1", "3 4 1", "4 5 1"])
        n = len(nodes)
        self.assertEqual(len(lp.jaccard_scores(adj)), n * (n - 1) // 2 - m)

    def test_scores_between_0_and_1(self):
        random.seed(3)
        lines = [f"{random.randint(1, 15)} {random.randint(1, 15)} 1"
                 for _ in range(40)]
        _, adj, _ = make_graph(lines)
        for _, _, s in lp.jaccard_scores(adj):
            self.assertTrue(0.0 <= s <= 1.0)


class TestKatz(unittest.TestCase):
    def test_path_graph_known_value(self):
        # 1-2-3, non-edge (1,3): walks l=2:1, l=4:2, l=6:4 (odd l: 0)
        # 0.1^2*1 + 0.1^4*2 + 0.1^6*4 = 0.010204
        _, adj, _ = make_graph(["1 2 1", "2 3 1"])
        res = lp.katz_scores(adj)
        self.assertEqual(len(res), 1)
        self.assertAlmostEqual(res[0][2], 0.010204, places=9)

    def test_disconnected_pair_scores_zero(self):
        nodes, adj, _ = make_graph(["1 2 1", "3 4 1"])
        d = {(nodes[i], nodes[j]): s for i, j, s in lp.katz_scores(adj)}
        self.assertEqual(d[(1, 3)], 0.0)

    def test_length_two_term_equals_common_neighbours(self):
        # With only l=2, KS = beta^2 * (#common neighbours)
        nodes, adj, _ = make_graph(["1 3 1", "1 4 1", "2 3 1", "2 4 1"])
        res = lp.katz_scores(adj, beta=0.1, min_l=2, max_l=2)
        d = {(nodes[i], nodes[j]): s for i, j, s in res}
        self.assertAlmostEqual(d[(1, 2)], 0.01 * 2)

    def test_matches_matrix_power_reference(self):
        random.seed(11)
        lines = [f"{random.randint(1, 12)} {random.randint(1, 12)} 1"
                 for _ in range(30)]
        _, adj, _ = make_graph(lines)
        ref = matrix_power_katz(adj, 0.1, 2, 6)
        for i, j, s in lp.katz_scores(adj):
            self.assertAlmostEqual(s, ref[i][j], places=9)

    def test_more_paths_means_higher_score(self):
        # pair (1,2) has two 2-hop routes, pair (1,5) has one
        nodes, adj, _ = make_graph(["1 3 1", "1 4 1", "2 3 1", "2 4 1",
                                    "4 5 1"])
        d = {(nodes[i], nodes[j]): s for i, j, s in lp.katz_scores(adj)}
        self.assertGreater(d[(1, 2)], d[(1, 5)])


class TestRankingAndOutput(unittest.TestCase):
    def test_sorted_non_increasing(self):
        scored = [(0, 1, 0.2), (0, 2, 0.9), (1, 2, 0.5)]
        out = lp.top_k(scored, 3)
        self.assertEqual([s for _, _, s in out], [0.9, 0.5, 0.2])

    def test_top_k_limits_length(self):
        scored = [(0, i, i / 10) for i in range(1, 6)]
        self.assertEqual(len(lp.top_k(scored, 2)), 2)

    def test_k_larger_than_available(self):
        scored = [(0, 1, 0.1), (0, 2, 0.2)]
        self.assertEqual(len(lp.top_k(scored, 100)), 2)

    def test_k_zero(self):
        self.assertEqual(lp.top_k([(0, 1, 0.1)], 0), [])

    def test_ties_broken_by_node_ids(self):
        scored = [(1, 2, 0.5), (0, 3, 0.5), (0, 1, 0.5)]
        self.assertEqual(lp.top_k(scored, 3),
                         [(0, 1, 0.5), (0, 3, 0.5), (1, 2, 0.5)])

    def test_output_file_format(self):
        node_list = [10, 20, 30]
        scored = [(0, 1, 0.5), (0, 2, 0.25)]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.txt")
            lp.write_top_k(path, scored, node_list, 2)
            with open(path) as f:
                lines = f.read().splitlines()
        self.assertEqual(lines, ["10 20 0.500000", "10 30 0.250000"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
