import cv2
import numpy as np


def compute_edge_map(grad_map, threshold=20):
    edge_map = (grad_map > threshold).astype(np.uint8) * 255
    return edge_map

def refine_edges(edge_map):
    kernel = np.ones((3,3), np.uint8)

    # remove noise
    edge_map = cv2.morphologyEx(edge_map, cv2.MORPH_OPEN, kernel)

    # strengthen edges
    edge_map = cv2.morphologyEx(edge_map, cv2.MORPH_CLOSE, kernel)

    return edge_map

def align_regions_to_edges(labels, edge_map, patch_size=16):
    h, w = labels.shape

    new_labels = labels.copy()

    for i in range(h):
        for j in range(w):
            for di, dj in [(0,1), (1,0)]:
                ni, nj = i + di, j + dj

                if ni >= h or nj >= w:
                    continue

                # check boundary in image space
                y1 = i * patch_size
                x1 = j * patch_size

                y2 = ni * patch_size
                x2 = nj * patch_size

                # extract boundary strip
                if i == ni:  # horizontal neighbor
                    boundary = edge_map[y1:y1+patch_size, x1+patch_size-1:x1+patch_size+1]
                else:  # vertical neighbor
                    boundary = edge_map[y1+patch_size-1:y1+patch_size+1, x1:x1+patch_size]

                # if strong edge exists → separate regions
                if np.mean(boundary) > 0:
                    continue
                else:
                    new_labels[ni, nj] = new_labels[i, j]

    return new_labels