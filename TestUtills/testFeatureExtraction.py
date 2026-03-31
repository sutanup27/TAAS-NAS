import cv2
import numpy as np

from Utills.Gradient import *
from Utills.Entropy import *
from Utills.Merge import *
from Utills.FeatureExtraction import extract_region_features
image_path = r'..\Dataset\BreaKHis_v2\40X\malignant\SOB_M_DC-14-2773-40-003.png'

img = cv2.imread(image_path)   # original image

emap = entropy_map(img, patch_size=16)
grad_map = compute_gradient(image_path)
labels = initialize_labels(emap)

merge_labels = merge_patches(emap, grad_map,labels, patch_size=16, threshold=20)

# ---- Step 6 ----
features = extract_region_features(img, merge_labels, patch_h=16, patch_w=16)
print("Feature extraction completed.")
print("Extracted features shape:", len(features))
print("Sample feature vector for region 1:", len(features[1]))