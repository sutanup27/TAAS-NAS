import cv2
import numpy as np


def compute_gradient(image_path):
    # Load image (grayscale)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Compute gradients
    Gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    Gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    # Gradient magnitude
    G = np.sqrt(Gx**2 + Gy**2)

    # Normalize for visualization
    G = cv2.normalize(G, None, 0, 255, cv2.NORM_MINMAX)
    G = np.uint8(G)

    return G

def show_gradient(image_path):
    gradient_map = compute_gradient(image_path)
    cv2.imshow("Gradient Map", gradient_map)
    cv2.waitKey(0)


image_path = r'..\Dataset\BreaKHis_v2\40X\malignant\SOB_M_DC-14-2773-40-003.png'  # Replace with your image path
show_gradient(image_path)
print("Gradient computation completed.")