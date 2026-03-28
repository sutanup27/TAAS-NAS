import cv2
import numpy as np
import Utills.Entropy as Entropy
import Utills.Gradient as Gradient

def boundary_strength(grad_map, i1, j1, i2, j2, patch_size):
    # get boundary pixels between two patches

    if i1 == i2:  # horizontal neighbors
        y = i1 * patch_size
        x1 = min(j1, j2) * patch_size + patch_size - 1
        x2 = x1 + 1

        return np.mean(grad_map[y:y+patch_size, x1:x2+1])

    elif j1 == j2:  # vertical neighbors
        x = j1 * patch_size
        y1 = min(i1, i2) * patch_size + patch_size - 1
        y2 = y1 + 1

        return np.mean(grad_map[y1:y2+1, x:x+patch_size])

    return 0

def merge_patches(ent_map, grad_map, labels, patch_size, threshold):
    h, w = ent_map.shape

    for i in range(h):
        for j in range(w):
            current_label = labels[i, j]

            # Check right neighbor
            if j < w - 1:
                right_label = labels[i, j + 1]
                if current_label != right_label:
                    strength = boundary_strength(grad_map, i, j, i, j + 1, patch_size)
                    if strength < threshold:
                        labels[labels == right_label] = current_label

            # Check down neighbor
            if i < h - 1:
                down_label = labels[i + 1, j]
                if current_label != down_label:
                    strength = boundary_strength(grad_map, i, j, i + 1, j, patch_size)
                    if strength < threshold:
                        labels[labels == down_label] = current_label

    return labels



