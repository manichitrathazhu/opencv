import cv2
import numpy as np
import time

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

mode = "normal"

lower_hsv = np.array([35, 60, 60])
upper_hsv = np.array([85, 255, 255])

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to grab frame.")
        break

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
    prev_time = curr_time

    if mode == "gray":
        display = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
    elif mode == "blur":
        display = cv2.GaussianBlur(frame, (15, 15), 0)
    elif mode == "canny":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 160)
        display = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    elif mode == "hsv":
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
        display = cv2.bitwise_and(frame, frame, mask=mask)
    else:
        display = frame.copy()

    cv2.putText(
        display,
        f"Mode: {mode.upper()} | FPS: {int(fps)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        display,
        "[0] Normal  [1] Gray  [2] Blur  [3] Canny  [4] HSV  [q] Quit",
        (10, display.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )

    cv2.imshow("Live Feed", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("0"):
        mode = "normal"
    elif key == ord("1"):
        mode = "gray"
    elif key == ord("2"):
        mode = "blur"
    elif key == ord("3"):
        mode = "canny"
    elif key == ord("4"):
        mode = "hsv"

cap.release()
cv2.destroyAllWindows()