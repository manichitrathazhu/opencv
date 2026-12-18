import cv2
import matplotlib.pyplot as plt

img = cv2.imread("E:/Internship/bb.jpg")
print(img.shape)
print(img.dtype)
print(img.size)

cv2.imshow("BGR Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

plt.imshow(img)
plt.axis("off")
plt.show()

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
plt.imshow(img_rgb)
plt.axis("off")
plt.show()
