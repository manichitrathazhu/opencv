import cv2
import matplotlib.pyplot as plt

image_path = "bb.jpg"
gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)


blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=1.4)

low_threshold = 50
high_threshold = 150
edges = cv2.Canny(blurred, low_threshold, high_threshold, apertureSize=3, L2gradient=True)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Original (Grayscale)")
plt.imshow(gray, cmap="gray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title(f"Canny Edges ({low_threshold}, {high_threshold})")
plt.imshow(edges, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()