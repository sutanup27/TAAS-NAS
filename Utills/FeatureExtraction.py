import numpy as np

def extract_region_features(image, labels, patch_h, patch_w):
    H_img, W_img = image.shape[:2]
    H_lab, W_lab = labels.shape

    region_pixels = {}
    region_coords = {}

    # -------------------------------
    # Collect pixels per region
    # -------------------------------
    for i in range(H_lab):
        for j in range(W_lab):
            label = labels[i, j]

            y1 = i * patch_h
            y2 = min(y1 + patch_h, H_img)

            x1 = j * patch_w
            x2 = min(x1 + patch_w, W_img)

            patch = image[y1:y2, x1:x2]

            pixels = patch.reshape(-1, 3)

            if label not in region_pixels:
                region_pixels[label] = []
                region_coords[label] = []

            region_pixels[label].append(pixels)
            region_coords[label].append([i, j])

    # -------------------------------
    # Compute features
    # -------------------------------
    region_features = {}

    for label in region_pixels:
        pixels = np.vstack(region_pixels[label])  # (N, 3)

        # ---- Color Features ----
        mean_color = np.mean(pixels, axis=0)
        std_color = np.std(pixels, axis=0)

        # ---- Spatial Features ----
        coords = np.array(region_coords[label])
        centroid = np.mean(coords, axis=0)  # (row, col)

        # ---- Final Feature Vector ----
        feature = np.concatenate([
            mean_color,   # 3
            std_color,    # 3
            centroid      # 2
        ])  # total = 8-dim

        region_features[label] = feature

    return region_features