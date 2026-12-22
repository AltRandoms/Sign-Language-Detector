"""The detector in a desktop window instead of the browser. Press Q to quit."""
import cv2

from function import (BOTTOM, LEFT, RIGHT, TOP, crop, draw_hand, extract_keypoints,
                      load_model, mediapipe_detection, mp_hands)
from reader import SignReader

reader = SignReader(load_model())
cap = cv2.VideoCapture(0)

with mp_hands.Hands(model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            print('No picture from the camera.')
            break
        keypoints = extract_keypoints(mediapipe_detection(crop(frame), hands))
        reader.read(keypoints)
        if keypoints is not None:
            draw_hand(crop(frame), keypoints)

        text = f'{reader.letter}  {reader.top[0]["confidence"]:.0%}' if reader.letter else 'No letter yet'
        cv2.rectangle(frame, (LEFT, TOP), (RIGHT, BOTTOM), (0, 200, 255), 2)
        cv2.rectangle(frame, (0, 0), (RIGHT, TOP), (0, 200, 255), -1)
        cv2.putText(frame, text, (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.imshow('ASL Sign Language Detector', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
