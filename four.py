import cv2
import matplotlib.pyplot as plt
import numpy as np


def show_transforms(
    image_path: str,
    resize_wh: tuple[int, int] = (300, 300),
    flip_code: int = 1,
) -> None:
  img_bgr = cv2.imread(image_path)

  original = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
  resized = cv2.resize(original, resize_wh, interpolation=cv2.INTER_AREA)
  h, w = original.shape[:2]
  center = (w / 2.0, h / 2.0)
  rot_mat = cv2.getRotationMatrix2D(center, angle=45.0, scale=1.0)
  cos, sin = abs(rot_mat[0, 0]), abs(rot_mat[0, 1])
  new_w = int(np.ceil(h * sin + w * cos))
  new_h = int(np.ceil(h * cos + w * sin))
  rot_mat[0, 2] += (new_w / 2.0) - center[0]
  rot_mat[1, 2] += (new_h / 2.0) - center[1]
  rotated = cv2.warpAffine(
      original, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE
  )
  flipped = cv2.flip(original, flip_code)
  panels = [
      ("Original", original),
      (f"Resized {resize_wh}", resized),
      ("Rotated 45°", rotated),
      ("Flipped", flipped),
  ]
  fig, axes = plt.subplots(2, 2, figsize=(10, 8))
  for ax, (title, panel) in zip(axes.flat, panels):
    ax.imshow(panel)
    ax.set_title(title)
    ax.axis("off")

  plt.tight_layout()
  plt.show()