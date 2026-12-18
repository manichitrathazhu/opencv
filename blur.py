import cv2
import matplotlib.pyplot as plt
import numpy as np

# Create a synthetic image with sharp edges and add salt-and-pepper noise
img = np.zeros((256, 256), dtype=np.uint8)
cv2.rectangle(img, (50, 50), (200, 200), 200, -1)
cv2.circle(img, (128, 128), 45, 80, -1)

rng = np.random.default_rng(42)
noisy = img.copy()
salt_pepper = rng.random(img.shape)
noisy[salt_pepper < 0.03] = 255
noisy[salt_pepper > 0.97] = 0

box_blur = cv2.blur(noisy, (5, 5))
gauss_blur = cv2.GaussianBlur(noisy, (5, 5), sigmaX=1.2)
median_blur = cv2.medianBlur(noisy, 5)

titles = ["Original", "Noisy (S&P)", "cv2.blur (5x5)", "GaussianBlur (5x5)", "medianBlur (5)"]
images = [img, noisy, box_blur, gauss_blur, median_blur]

fig, axes = plt.subplots(1, 5, figsize=(16, 3.5))
for ax, im, title in zip(axes, images, titles):
    ax.imshow(im, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()