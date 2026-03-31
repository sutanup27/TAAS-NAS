import numpy as np

def build_region_adjacency_graph(labels, region_features):
    H, W = labels.shape

    graph = {
        "nodes": {},   # label → feature
        "edges": []    # (u, v, weight)
    }

    # -------------------------------
    # Add nodes
    # -------------------------------
    for label, feat in region_features.items():
        graph["nodes"][label] = feat

    # -------------------------------
    # Find adjacency (grid neighbors)
    # -------------------------------
    edges_set = set()

    for i in range(H):
        for j in range(W):
            current = labels[i, j]

            for di, dj in [(0, 1), (1, 0)]:  # right, down
                ni, nj = i + di, j + dj

                if ni >= H or nj >= W:
                    continue

                neighbor = labels[ni, nj]

                if current != neighbor:
                    edge = tuple(sorted((current, neighbor)))
                    edges_set.add(edge)

    # -------------------------------
    # Compute edge weights
    # -------------------------------
    for (u, v) in edges_set:
        f1 = region_features[u]
        f2 = region_features[v]

        # Euclidean distance (dissimilarity)
        dist = np.linalg.norm(f1 - f2)

        # Convert to similarity (optional)
        similarity = 1 / (1 + dist)

        graph["edges"].append((u, v, similarity))

    return graph