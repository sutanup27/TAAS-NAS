import cv2
import numpy as np
import Utills.Gradient as Gradient
import Utills.Entropy as Entropy
from Utills.Merge import merge_patches


image_path = r'..\Dataset\BreaKHis_v2\40X\malignant\SOB_M_DC-14-2773-40-003.png'
grad_map=Gradient.compute_gradient(image_path)
ent_map=Entropy.entropy_map(cv2.imread(image_path), patch_size=16)
labels = Entropy.initialize_labels(ent_map)
merged_labels = merge_patches(ent_map, grad_map, labels, patch_size=16, threshold=20)
print("Merging completed.")
print("Unique regions after merging:", len(np.unique(merged_labels)))
