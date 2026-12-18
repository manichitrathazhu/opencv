
import cv2
import numpy as np
from collections import deque

# Start webcam
cap = cv2.VideoCapture(0)

# Store previous object positions
trail = deque(maxlen=50)

# Define tracking zone (x1, y1, x2, y2)
zone_x1 = 200
zone_y1 = 100
zone_x2 = 450
zone_y2 = 350

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Flip camera for mirror view
    frame = cv2.flip(frame, 1)

    # Convert BGR to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Red color HSV ranges
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])

    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    # Create color masks
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    mask = cv2.bitwise_or(mask1, mask2)

    # Remove noise
    mask = cv2.GaussianBlur(mask, (9, 9), 0)

    # Find object contours
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    object_detected = False

    # Draw tracking zone
    cv2.rectangle(
        frame,
        (zone_x1, zone_y1),
        (zone_x2, zone_y2),
        (255, 255, 0),
        2
    )

    if contours:

        # Find largest contour
        largest = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(largest)

        if area > 500:

            object_detected = True

            # Calculate bounding rectangle
            x, y, w, h = cv2.boundingRect(largest)

            # Calculate object center
            cx = x + w // 2
            cy = y + h // 2

            # Add position to trail
            trail.append((cx, cy))

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Draw center point
            cv2.circle(
                frame,
                (cx, cy),
                5,
                (0, 0, 255),
                -1
            )

            # Check whether object is inside zone
            if (zone_x1 < cx < zone_x2 and
                zone_y1 < cy < zone_y2):

                cv2.putText(
                    frame,
                    "ALERT: OBJECT ENTERED ZONE!",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            else:
                cv2.putText(
                    frame,
                    "Object Outside Zone",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

    # Draw object movement trail
    for i in range(1, len(trail)):

        cv2.line(
            frame,
            trail[i - 1],
            trail[i],
            (255, 0, 255),
            2
        )

    # Display tracking status
    if not object_detected:
        cv2.putText(
            frame,
            "Object Not Detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    # Show webcam
    cv2.imshow("Color Object Tracking", frame)

    # Show color detection mask
    cv2.imshow("Object Mask", mask)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()