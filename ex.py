from pathlib import Path
import cv2

path = Path(r"E:\Internship\bb.jpg")
if not path.is_file():
    raise FileNotFoundError(f"Missing file: {path.resolve()}")

img = cv2.imread(str(path))
if img is None:
    raise ValueError(f"OpenCV could not decode image: {path.resolve()}")

print(img.shape)
print(img.dtype)
print(img.size)