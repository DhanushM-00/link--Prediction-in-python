"""
link_prediction.py
Link prediction on an undirected graph using
  1. Jaccard's coefficient (JC)
  2. Katz score (KS_beta, l = 2..6, beta = 0.1)

Input : contact-high-school-proj-graph.txt  (lines: i j w, w is ignored)
Output: Jaccard.txt and Katz.txt            (lines: node1 node2 score)

No graph libraries are used. The graph is stored as adjacency lists.
Usage : python link_prediction.py [K]
"""
import sys

FILE_NAME = "contact-high-school-proj-graph.txt"
BETA = 0.1
MIN_L, MAX_L = 2, 6


# ---------------- Part 1: graph as adjacency lists ----------------
def load_graph(filename):
    """Return (node_list, adj, num_edges).
    node_list[i] is the original id of internal node i,
    adj[i] is the list of internal neighbour indices of node i."""
    edges = set()
    with open(filename) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue                        # blank / malformed line
            a, b = int(parts[0]), int(parts[1])  # weight is ignored
            if a == b:
                continue                        # no self edges
            edges.add((min(a, b), max(a, b)))   # set removes multiple edges
    node_list = sorted({v for e in edges for v in e})
    index = {v: i for i, v in enumerate(node_list)}
    adj = [[] for _ in node_list]
    for a, b in edges:
        adj[index[a]].append(index[b])
        adj[index[b]].append(index[a])
    return node_list, adj, len(edges)


# ---------------- Part 2.1: Jaccard's coefficient ----------------
def jaccard_scores(adj):
    """Return list of (i, j, JC) for every non-edge i < j."""
    n = len(adj)
    nbr = [set(a) for a in adj]
    result = []
    for i in range(n):
        for j in range(i + 1, n):
            if j in nbr[i]:
                continue                        # only non-existent edges
            union = len(nbr[i] | nbr[j])
            score = len(nbr[i] & nbr[j]) / union if union else 0.0
            result.append((i, j, score))
    return result


# ---------------- Part 2.2: Katz score ----------------
def katz_scores(adj, beta=BETA, min_l=MIN_L, max_l=MAX_L):
    """Return list of (i, j, KS) for every non-edge i < j.
    For each source s, a BFS-style level expansion counts the walks of
    length exactly l from s to every node (this equals (A^l)[s][t])."""
    n = len(adj)
    nbr = [set(a) for a in adj]
    result = []
    for s in range(n):
        score = [0.0] * n
        cur = [0] * n
        cur[s] = 1                              # one walk of length 0
        for l in range(1, max_l + 1):
            nxt = [0] * n
            for u in range(n):
                if cur[u]:
                    for v in adj[u]:
                        nxt[v] += cur[u]
            cur = nxt
            if l >= min_l:
                w = beta ** l
                for t in range(n):
                    score[t] += w * cur[t]
        for t in range(s + 1, n):
            if t not in nbr[s]:
                result.append((s, t, score[t]))
    return result


# ---------------- Ranking and output ----------------
def top_k(scored, k):
    """Sort by non-increasing score (ties by node ids) and keep k."""
    return sorted(scored, key=lambda x: (-x[2], x[0], x[1]))[:k]


def write_top_k(filename, scored, node_list, k):
    with open(filename, "w") as f:
        for i, j, s in top_k(scored, k):
            f.write(f"{node_list[i]} {node_list[j]} {s:.6f}\n")


def main(argv):
    node_list, adj, m = load_graph(FILE_NAME)
    print("Nodes:", len(node_list), "Edges:", m)
    k = int(argv[1]) if len(argv) > 1 else int(input("Enter K: "))
    write_top_k("Jaccard.txt", jaccard_scores(adj), node_list, k)
    write_top_k("Katz.txt", katz_scores(adj), node_list, k)
    print("Done: Jaccard.txt and Katz.txt written")


if __name__ == "__main__":
    main(sys.argv)
