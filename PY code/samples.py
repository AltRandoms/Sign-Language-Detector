"""Checks, saves, lists and removes training samples.

A sample is a photo in Image/<letter>/<number>.png plus 30 frames of hand points in
MP_Data/<letter>/<number>/. J and Z only have the hand points. Removed samples are
moved to a "removed" folder, so they can be restored.
"""
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import function
from motion import MOVING, MotionTracker, centered, drawn_path, path_score
from function import (BOTTOM, LEFT, LETTERS, RIGHT, SEQUENCE_LENGTH, TOP, extract_keypoints,
                      mediapipe_detection, mp_hands)

PHOTO_SIZE = np.array([RIGHT - LEFT, BOTTOM - TOP])
STILL_LETTERS = [letter for letter in LETTERS if letter not in MOVING]
CLIP_FILE = 'seconds.npy'   # only saved with movements, holds their length
saving = threading.Lock()


def photo_path(letter, number, removed=False):
    return os.path.join(function.IMAGE_PATH, *(['removed'] if removed else []), letter, f'{number}.png')


def recording_path(letter, number, removed=False):
    return os.path.join(function.DATA_PATH, *(['removed'] if removed else []), letter, str(number))


def numbers(letter, removed=False, every=False):
    """The numbers of a letter's photos and recordings. For J and Z only movements
    count, unless every is True."""
    def names(path):
        folder = os.path.dirname(path)
        return os.listdir(folder) if os.path.isdir(folder) else []
    photos = {int(n[:-4]) for n in names(photo_path(letter, 0, removed)) if n.endswith('.png') and n[:-4].isdigit()}
    recordings = {int(n) for n in names(recording_path(letter, 0, removed)) if n.isdigit()}
    if letter in MOVING and not every:
        return set(), {n for n in recordings if os.path.exists(os.path.join(recording_path(letter, n, removed), CLIP_FILE))}
    return photos, recordings


def save_recording(letter, number, frames):
    folder = recording_path(letter, number)
    os.makedirs(folder, exist_ok=True)
    for i, points in enumerate(frames):
        np.save(os.path.join(folder, str(i)), np.reshape(points, 63))


def save_sample(letter, photo, frames, seconds=None):
    with saving:
        # Numbers are never reused, so a removed sample can always come back
        used = set().union(*numbers(letter, every=True), *numbers(letter, True, every=True))
        number = max(used, default=-1) + 1
        save_recording(letter, number, frames)
        if seconds is None:
            os.makedirs(os.path.dirname(photo_path(letter, number)), exist_ok=True)
            cv2.imwrite(photo_path(letter, number), photo)
        else:
            np.save(os.path.join(recording_path(letter, number), CLIP_FILE), seconds)
    return number


def count_samples():
    return {letter: len(set().union(*numbers(letter))) for letter in LETTERS}


def list_samples(letter):
    """Newest first. Samples without a photo come with points to draw instead."""
    photos, recordings = numbers(letter)

    def describe_clip(number):
        folder = recording_path(letter, number)
        frames = np.array([np.load(os.path.join(folder, f'{i}.npy')) for i in range(SEQUENCE_LENGTH)]).reshape(-1, 21, 3)
        # Mirrored back to how the signer drew it
        trail = (centered(drawn_path(frames, letter)) * [-100, 100]).round(1)
        return {'number': number, 'photo': False, 'status': 'used', 'trail': trail.tolist()}

    def describe(number):
        points = None
        if number in recordings:
            path = os.path.join(recording_path(letter, number), '0.npy')
            points = np.load(path).reshape(21, 3) if os.path.exists(path) else np.zeros((21, 3))
        sample = {'number': number, 'photo': number in photos,
                  'status': 'new' if points is None else 'used' if points.any() else 'no hand'}
        if number not in photos:
            sample['points'] = (points[:, :2] * PHOTO_SIZE).round().tolist()
        return sample

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(describe_clip if letter in MOVING else describe, sorted(photos | recordings, reverse=True)))


def move_sample(letter, number, remove=True):
    """Removes a sample, or restores it with remove=False."""
    moved = False
    with saving:
        for path in (photo_path, recording_path):
            source, target = path(letter, number, not remove), path(letter, number, remove)
            if os.path.exists(source) and not os.path.exists(target):
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.move(source, target)
                moved = True
    return moved


def photo_reader():
    return mp_hands.Hands(model_complexity=0, max_num_hands=1,
                          min_detection_confidence=0.3, min_tracking_confidence=0.3)


def read_photo(image, hands):
    """30 frames of hand points from one photo, or None if no hand is found."""
    frames = [extract_keypoints(mediapipe_detection(image, hands)) for _ in range(SEQUENCE_LENGTH)]
    return None if any(points is None for points in frames) else frames


def read_new_photos():
    """Reads photos that have no recording yet, such as ones copied into Image/."""
    read = 0
    with photo_reader() as hands:
        for letter in STILL_LETTERS:
            photos, recordings = numbers(letter)
            for number in sorted(photos - recordings):
                image = cv2.imread(photo_path(letter, number))
                frames = read_photo(image, hands) if image is not None else None
                if frames:
                    save_recording(letter, number, frames)
                    read += 1
    return read


def find_hand(image):
    """The corners of the hand in pixels, or None. MediaPipe misses hands that are very
    large or small in a picture, so this also tries wider margins and a closer crop."""
    h, w = image.shape[:2]
    with mp_hands.Hands(static_image_mode=True, model_complexity=0, max_num_hands=1,
                        min_detection_confidence=0.3) as finder:
        for margin in (0, .25, .6, -1 / 6):
            x, y = int(w * margin), int(h * margin)
            view = (image[-y:h + y, -x:w + x] if margin < 0 else
                    cv2.copyMakeBorder(image, y, y, x, x, cv2.BORDER_CONSTANT))
            points = extract_keypoints(mediapipe_detection(view, finder))
            if points is not None:
                pixels = points[:, :2] * view.shape[1::-1] - [x, y]
                return pixels.min(0), pixels.max(0)


def add_photo(letter, data):
    """Adds a picture of any size. Returns the problem, if there was one."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return 'not a picture this app can open'
    image = cv2.resize(image, None, fx=(f := min(1, 1600 / max(image.shape[:2]))), fy=f,
                       interpolation=cv2.INTER_AREA)
    corners = find_hand(image)
    if corners is None:
        return 'no hand found'
    # Crop around the hand, in the same shape as the camera frame
    low, high = corners
    half = PHOTO_SIZE * ((high - low) / PHOTO_SIZE).max() / .65 / 2
    left, top = np.round((low + high) / 2 - half).astype(int)
    width, height = np.round(half * 2).astype(int)
    pad = int(max(width, height))
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    photo = cv2.resize(padded[top + pad:top + pad + height, left + pad:left + pad + width],
                       tuple(int(n) for n in PHOTO_SIZE), interpolation=cv2.INTER_AREA)
    with photo_reader() as hands:
        frames = read_photo(photo, hands)
    if not frames:
        return 'no hand found'
    save_sample(letter, photo, frames)


class PhotoTaker:
    """Says what to fix in the camera picture, and takes a photo once 30 frames in a
    row look good."""
    GOAL = 10            # photos per run
    DARK, BRIGHT = 50, 200
    SMALL, LARGE = .3, .92
    BLURRY = 4
    MOVED = .05          # between two frames, as a share of the hand's size
    ALIKE = .045         # average difference in hand shape

    def __init__(self, letter, on=False):
        self.letter, self.on = letter, on
        self.frames, self.shapes = [], []
        self.taken, self.note, self.last = 0, '', None

    def look(self, area, points):
        self.note = self.problem(area, points)
        self.last = points
        if self.note or not self.on:
            self.frames = []
            self.note = self.note or 'Looks good'
            return
        self.frames.append(points)
        self.note = 'Hold still'
        if len(self.frames) == SEQUENCE_LENGTH:
            save_sample(self.letter, area, self.frames)
            self.shapes.append(self.shape(points))
            self.frames = []
            self.taken += 1
            self.on = self.taken < self.GOAL

    def shape(self, points):
        pixels = (points[:, :2] - points[0, :2]) * PHOTO_SIZE
        return pixels / (np.linalg.norm(pixels, axis=1).max() + 1e-6)

    def problem(self, area, points):
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        if points is None:
            return ('Too dark. Add some light' if gray.mean() < 35 else
                    'Too bright. Turn away from the light' if (gray > 245).mean() > .3 else
                    'Put one hand in the frame')
        low, high = points[:, :2].min(0), points[:, :2].max(0)
        if low.min() < .01 or high.max() > .99:
            return 'Move your whole hand into the frame'
        x0, y0, x1, y1 = (np.concatenate([low, high]) * np.tile(PHOTO_SIZE, 2)).astype(int)
        hand = gray[y0:y1 + 1, x0:x1 + 1]
        if hand.mean() < self.DARK:
            return 'Too dark. Add some light'
        if hand.mean() > self.BRIGHT or (hand > 245).mean() > .15:
            return 'Too bright. Turn away from the light'
        size = (high - low).max()
        if size < self.SMALL:
            return 'Move closer to the camera'
        if size > self.LARGE:
            return 'Move back a little'
        if np.abs((low + high) / 2 - .5).max() > .24:
            return 'Center your hand'
        pixels = points[:, :2] * PHOTO_SIZE
        reach = np.linalg.norm(pixels - pixels[0], axis=1).max() + 1e-6
        for before, limit in ((self.last, self.MOVED), (self.frames[0] if self.frames else None, self.MOVED * 4)):
            if before is not None and np.linalg.norm(pixels - before[:, :2] * PHOTO_SIZE, axis=1).mean() / reach > limit:
                return 'Hold still'
        if cv2.Laplacian(cv2.resize(hand, (160, 160)), cv2.CV_64F).var() < self.BLURRY:
            return 'Blurry. Hold still or wipe the lens'
        if self.on and not self.frames and self.shapes:
            shape = self.shape(points)
            if min(np.linalg.norm(shape - s, axis=1).mean() for s in self.shapes) < self.ALIKE:
                return 'Photo taken. Tilt your hand a little'
        return ''

    def status(self):
        return {'letter': self.letter, 'on': self.on, 'note': self.note, 'taken': self.taken,
                'goal': self.GOAL, 'ready': len(self.frames) / SEQUENCE_LENGTH}


class ClipTaker(PhotoTaker):
    """Records J and Z: waits for a steady hand, then saves the next movement."""
    SMALL, LARGE = .2, .7     # leaves room to move
    STEADY = 10               # good frames before a movement counts
    ALIKE = 0

    def __init__(self, letter, on=False):
        super().__init__(letter, on)
        self.motion = MotionTracker()
        self.steady, self.message_until = 0, 0

    def look(self, area, points):
        now = time.monotonic()
        problem = self.problem(area, points)
        self.last = points
        if not self.on:
            self.note = problem or 'Looks good'
            return
        ready = self.steady >= self.STEADY
        movement = self.motion.add(points, now)
        if movement and ready:
            self.steady = 0
            self.finish(*movement)
            self.message_until = now + 1.5
        elif now < self.message_until:
            self.steady = 0
        elif self.motion.moving and ready:
            self.note = 'Keep drawing, then stop'
        elif self.motion.moving or problem:
            self.steady = 0
            self.note = problem or 'Hold still'
        else:
            self.steady += 1
            self.note = f'Draw the {self.letter} now' if self.steady >= self.STEADY else 'Hold still'

    def finish(self, frames, seconds):
        if path_score(frames, self.letter) < .4:
            self.note = f'That path was not a {self.letter}. Try again'
            return
        save_sample(self.letter, None, frames, seconds)
        self.taken += 1
        self.on = self.taken < self.GOAL
        self.note = 'Saved. Go back to the start'

    def status(self):
        return {**super().status(), 'ready': min(self.steady / self.STEADY, 1)}


def taker_for(letter, on=False):
    return (ClipTaker if letter in MOVING else PhotoTaker)(letter, on)
