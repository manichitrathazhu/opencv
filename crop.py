import cv2
import matplotlib.pyplot as plt

img = cv2.imread("E:/Internship/bb.jpg")
crop = img[50:200, 100:250].copy()
paste_y, paste_x = 300, 400
h,w = crop.shape[:2]
img[paste_y : paste_y + h, paste_x : paste_x + w] = crop
cv2.rectangle(img, (paste_x, paste_y), (paste_x + w, paste_y + h), (0, 255, 0), 2)
center = (paste_x + w // 2, paste_y + h // 2)
cv2.circle(img, center, radius=30, color=(0, 0, 255), thickness=2)
cv2.putText(
    img,
    "Pasted Region",
    (paste_x, paste_y - 10),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (255, 255, 0),
    2,
    cv2.LINE_AA,
)
cv2.imwrite("output.jpg", img)