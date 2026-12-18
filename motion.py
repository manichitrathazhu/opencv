
import cv2
import os

cap = cv2.VideoCapture(0)

# Video properties
fourcc = cv2.VideoWriter_fourcc(*'XVID')
fps = 20.0

recording = False
video_writer = None

# Motion detection settings
previous_frame = None
motion_threshold = 5000
output_file = "motion_detected.avi"

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    if previous_frame is not None:

        # Calculate frame difference
        diff = cv2.absdiff(previous_frame, gray)

        # Apply threshold
        thresh = cv2.threshold(diff, 25, 255,
                               cv2.THRESH_BINARY)[1]

        thresh = cv2.dilate(thresh, None, iterations=2)

        # Count changed pixels
        motion_pixels = cv2.countNonZero(thresh)

        if motion_pixels > motion_threshold:

            if not recording:
                height, width = frame.shape[:2]

                video_writer = cv2.VideoWriter(
                    output_file,
                    fourcc,
                    fps,
                    (width, height)
                )

                recording = True
                print("Motion detected - Recording started")

            # Save frames only during motion
            video_writer.write(frame)

        else:
            if recording:
                video_writer.release()
                video_writer = None
                recording = False
                print("Motion stopped - Recording saved")

        cv2.imshow("Motion Detection", thresh)

    previous_frame = gray.copy()

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
if video_writer is not None:
    video_writer.release()

cap.release()
cv2.destroyAllWindows()