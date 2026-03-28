import cv2
import Utills.Entropy as Entropy


image_path = r'..\Dataset\BreaKHis_v2\40X\malignant\SOB_M_DC-14-2773-40-003.png'

img = cv2.imread(image_path)

emap = Entropy.entropy_map(img, patch_size=8)
labels = Entropy.initialize_labels(emap)

print("Entropy map computed.")
print("Entropy map shape:", emap.shape)
print("Image shape:", img.shape)
print("Labels shape:", labels)