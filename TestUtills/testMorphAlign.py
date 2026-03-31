import cv2
import numpy as np
import Utills.Gradient as Gradient
import Utills.MorphAlign as MorphAlign
import Utills.Entropy as Entropy
from Utills.Merge import merge_patches

image_path = r'..\Dataset\BreaKHis_v2\40X\malignant\SOB_M_DC-14-2773-40-003.png'

# Compute gradient and edge maps from a sample image
grad_map = Gradient.compute_gradient(image_path)
edge_map = MorphAlign.compute_edge_map(grad_map, threshold=20)
refined_edge_map = MorphAlign.refine_edges(edge_map)

# Create a small patch-grid label map to validate alignment behavior
labels = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
], dtype=np.int32)

aligned_labels = MorphAlign.align_regions_to_edges(labels, refined_edge_map, patch_size=16)


print("MorphAlign test completed.")
print("Gradient map shape:", grad_map.shape)
print("Edge map shape:", edge_map.shape)
print("Refined edge map shape:", refined_edge_map.shape)
print("Original labels:\n", labels)
print("Aligned labels:\n", aligned_labels)
print("Unique aligned labels:", len(np.unique(aligned_labels)))

ent_map=Entropy.entropy_map(cv2.imread(image_path), patch_size=16)
labels = Entropy.initialize_labels(ent_map)
merged_labels = merge_patches(ent_map, grad_map, labels, patch_size=16, threshold=20)
alligned_labels = MorphAlign.align_regions_to_edges(merged_labels, refined_edge_map, patch_size=16)
print()
print("Merging completed.")
print("Unique regions after merging:", len(np.unique(merged_labels))) 
print("Unique regions after morphological alignment:", len(np.unique(alligned_labels)))