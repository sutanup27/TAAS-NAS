import cv2
import numpy as np


# -------------------------------
# Intensity Entropy (grayscale)
# -------------------------------
def compute_entropy_intensity(patch_gray):
    hist = cv2.calcHist([patch_gray], [0], None, [256], [0,256])
    hist = hist.ravel() / (hist.sum() + 1e-8)
    hist = hist[hist > 0]
    return -np.sum(hist * np.log2(hist))


# -------------------------------
# Gradient Entropy
# -------------------------------
def compute_entropy_gradient(patch_gray):
    gx = cv2.Sobel(patch_gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(patch_gray, cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx**2 + gy**2)

    if grad.max() == 0:
        return 0.0

    hist, _ = np.histogram(grad, bins=256, range=(0, grad.max()))
    hist = hist / (hist.sum() + 1e-8)
    hist = hist[hist > 0]

    return -np.sum(hist * np.log2(hist))


# -------------------------------
# Color Entropy (per-channel)
# -------------------------------
def compute_color_entropy(patch):
    H_b = compute_entropy_intensity(patch[:, :, 0])
    H_g = compute_entropy_intensity(patch[:, :, 1])
    H_r = compute_entropy_intensity(patch[:, :, 2])

    return (H_b + H_g + H_r) / 3.0


# -------------------------------
# Combined Entropy
# -------------------------------
def compute_entropy(patch, type='both', alpha=0.33 ,beta=0.33):
    # Convert once
    patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

    H_intensity = compute_entropy_intensity(patch_gray)
    H_gradient = compute_entropy_gradient(patch_gray)
    H_color = compute_color_entropy(patch)

    if type == 'intensity':
        return H_intensity
    elif type == 'gradient':
        return H_gradient
    elif type == 'color':
        return H_color
    else:
        # combined
        return alpha * H_intensity + beta * H_gradient + (1 - alpha - beta) * H_color


# -------------------------------
# Entropy Map
# -------------------------------
def entropy_map(image, patch_size=16):
    h, w = image.shape[:2]

    # ---- Pad image to make it divisible ----
    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size

    image = cv2.copyMakeBorder(
        image,
        0, pad_h,
        0, pad_w,
        borderType=cv2.BORDER_REFLECT
    )

    H, W = image.shape[:2]

    ent_map = np.zeros((H // patch_size, W // patch_size))

    # ---- Process all patches (no skipping) ----
    for i in range(0, H, patch_size):
        for j in range(0, W, patch_size):
            patch = image[i:i+patch_size, j:j+patch_size]

            ent = compute_entropy(patch)
            ent_map[i // patch_size, j // patch_size] = ent

    return ent_map

def initialize_labels(ent_map):
    h, w = ent_map.shape
    labels = np.arange(h * w).reshape(h, w)
    return labels

