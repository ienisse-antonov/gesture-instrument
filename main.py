import cv2
import mediapipe as mp
from lines import StringBatch
from pyo import Server
import numpy as np

s = Server(
    sr=48000,
    nchnls=2,
    buffersize=256,
    duplex=0
).boot()
s.start()
s.amp = 0.6


options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=2,
)
landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)


mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

def draw_landmarks_on_image(rgb_image, detection_result):
  hand_landmarks_list = detection_result.hand_landmarks
  handedness_list = detection_result.handedness
  # On macOS, mp.Image.create_from_file() returns RGBA data. The drawing
  # utilities need three channels, so drop the alpha channel if there is one.
  annotated_image = np.copy(rgb_image[:, :, :3])

  # Loop through the detected hands to visualize.
  for idx in range(len(hand_landmarks_list)):
    hand_landmarks = hand_landmarks_list[idx]
    handedness = handedness_list[idx]

    # Draw the hand landmarks.
    mp_drawing.draw_landmarks(
      annotated_image,
      hand_landmarks,
      mp_hands.HAND_CONNECTIONS,
      mp_drawing_styles.get_default_hand_landmarks_style(),
      mp_drawing_styles.get_default_hand_connections_style())

  return annotated_image

strings = StringBatch()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

try:
    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        detected = landmarker.detect(mp_image)
        height, width, _ = frame.shape
        frame = draw_landmarks_on_image(frame, detected)
        frame = strings.generate_lines(frame, detected, height, width)
        cv2.imshow("camera", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()