from pathlib import Path
import cv2
import numpy as np


def analyze_image_file(image_path, output_dir, min_area=500):
    """Load an image file, detect contours, count objects, and label areas."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Skipping unreadable file: {image_path}")
        return None

    output = frame.copy()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    for idx, contour in enumerate(valid_contours, start=1):
        area = cv2.contourArea(contour)

        cv2.drawContours(output, [contour], -1, (0, 255, 0), 2)

        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            x, y, _, _ = cv2.boundingRect(contour)
            cx, cy = x + 10, y + 20

        label = f"#{idx}: {area:.0f} px^2"

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        top_left = (max(0, cx - text_w // 2 - 4), max(0, cy - text_h - 6))
        bottom_right = (cx + text_w // 2 + 4, cy + baseline + 2)
        cv2.rectangle(output, top_left, bottom_right, (20, 20, 20), -1)

        cv2.putText(
            output,
            label,
            (cx - text_w // 2, cy - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    summary = f"Count: {len(valid_contours)}"
    cv2.rectangle(output, (10, 10), (190, 48), (20, 20, 20), -1)
    cv2.putText(
        output,
        summary,
        (18, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{image_path.stem}_counted{image_path.suffix}"
    cv2.imwrite(str(out_path), output)

    print(f"\nFile: {image_path.name} -> Count: {len(valid_contours)} (saved to {out_path})")
    for i, c in enumerate(valid_contours, start=1):
        print(f"  #{i}: {cv2.contourArea(c):.1f} px^2")

    return output


def process_folder(input_folder, output_folder="output_images", min_area=500, show=False):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    in_dir = Path(input_folder)
    out_dir = Path(output_folder)

    image_files = sorted(
        p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in extensions
    )

    if not image_files:
        print(f"No image files found in: {in_dir.resolve()}")
        return

    for img_file in image_files:
        result = analyze_image_file(img_file, out_dir, min_area=min_area)
        if show and result is not None:
            cv2.imshow(img_file.name, result)
            cv2.waitKey(0)

    if show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    process_folder(
        input_folder="photos",
        output_folder="results",
        min_area=500,
        show=False,  
    )