import cv2
import mediapipe as mp
import os
import urllib.request

# Download model if not exists
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading hand model... please wait")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        model_path
    )
    print("Download done!")

# Fingertip IDs
tip_ids = [4, 8, 12, 16, 20]

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    finger_count = 0

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            lm = hand_landmarks
            h, w, _ = frame.shape

            # Draw dots on hand
            for landmark in lm:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 6, (0, 255, 0), -1)

            # Thumb
            if lm[4].x < lm[3].x:
                finger_count += 1

            # Other 4 fingers
            for tip in tip_ids[1:]:
                if lm[tip].y < lm[tip - 2].y:
                    finger_count += 1

    cv2.putText(frame, f'Fingers: {finger_count}', (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)

    cv2.imshow("Finger Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()