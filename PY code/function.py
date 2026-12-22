"""Shared by the other files: paths, hand tracking and loading the model."""
import json
import os

import cv2
import mediapipe as mp
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_PATH = os.path.join(PROJECT_DIR, 'Image')
DATA_PATH = os.path.join(PROJECT_DIR, 'MP_Data')
MODEL_PATH = os.path.join(PROJECT_DIR, 'model.json')
WEIGHTS_PATH = os.path.join(PROJECT_DIR, 'model.h5')
INFO_PATH = os.path.join(PROJECT_DIR, 'model_info.json')

LETTERS = [chr(65 + i) for i in range(26)]
SEQUENCE_LENGTH = 30  # frames per sign

# The part of the 640 x 480 camera picture where the hand goes
TOP, BOTTOM, LEFT, RIGHT = 40, 400, 0, 300

mp_hands = mp.solutions.hands


def crop(frame):
    return frame[TOP:BOTTOM, LEFT:RIGHT]


def mediapipe_detection(image, hands):
    return hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def extract_keypoints(results):
    """21 points as x, y, z, or None when there is no hand."""
    if not results.multi_hand_landmarks:
        return None
    return np.array([[p.x, p.y, p.z] for p in results.multi_hand_landmarks[0].landmark])


def draw_hand(image, keypoints, line=(0, 200, 255), dot=(255, 255, 255)):
    h, w = image.shape[:2]
    points = [(int(x * w), int(y * h)) for x, y, _ in keypoints]
    size = max(1, round(w / 144))
    for a, b in mp_hands.HAND_CONNECTIONS:
        cv2.line(image, points[a], points[b], line, size, cv2.LINE_AA)
    for point in points:
        cv2.circle(image, point, round(size * 1.4), dot, -1, cv2.LINE_AA)


def hand_shape(windows):
    """Turns hand points into model input, from (n, 30, 21, 3) to (n, 30, 63).

    Points are measured from the wrist and divided by the hand size, so position and
    distance don't matter. The wrist slot holds how far the hand has moved instead.
    """
    points = np.asarray(windows, np.float32) * [RIGHT - LEFT, BOTTOM - TOP, RIGHT - LEFT]
    wrist = points[:, :, :1]
    shape = points - wrist
    size = np.linalg.norm(shape, axis=3).max(axis=2)[:, :, None, None] + 1e-6
    shape = shape / size
    shape[:, :, :1] = (wrist - wrist[:, :1]) / size[:, :1]
    return shape.reshape(len(points), SEQUENCE_LENGTH, 63).astype(np.float32)


def has_model():
    return all(os.path.exists(path) for path in (MODEL_PATH, WEIGHTS_PATH, INFO_PATH))


def load_model():
    """Returns a function that scores every letter for a batch of signs."""
    import tensorflow as tf
    from keras.models import model_from_json

    if not has_model():
        raise SystemExit('No model yet. Train one on the Train page or with trainmodel.py.')
    with open(MODEL_PATH) as f:
        model = model_from_json(f.read())
    model.load_weights(WEIGHTS_PATH)

    # Compiling takes a reading from about 30 ms to 2 ms
    @tf.function(input_signature=[tf.TensorSpec((None, SEQUENCE_LENGTH, 63), tf.float32)])
    def run(x):
        return model(x, training=False)

    def score(windows):
        return run(hand_shape(windows)).numpy()

    score(np.zeros((1, SEQUENCE_LENGTH, 21, 3)))
    return score
