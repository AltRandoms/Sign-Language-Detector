"""Turns a stream of hand points into letters."""
import time

import numpy as np

from function import LETTERS, SEQUENCE_LENGTH
from motion import MOVING, MotionTracker, path_score

MOVING_LETTERS = [LETTERS.index(letter) for letter in MOVING]


class SignReader:
    THRESHOLD = 0.8
    STABLE_FRAMES = 6    # readings in a row that must agree
    MISSED_FRAMES = 5    # frames without a hand before it starts over
    SHOW_MOVE = 1.5      # seconds a J or Z stays on screen
    TOP_N = 5

    def __init__(self, score):
        self.score = score
        self.motion = MotionTracker()
        self.move = None        # the last finished movement
        self.moves = 0
        self.read_moves = True
        self.shown_until = 0
        self.clear()

    def clear(self):
        self.window, self.recent, self.missed = [], [], 0
        self.top, self.letter = [], None

    def read(self, keypoints, now=None):
        """Call this on every frame, then check .letter, .top and .move."""
        now = time.monotonic() if now is None else now
        finished = self.motion.add(keypoints, now)
        if finished and self.read_moves:
            self.read_movement(finished[0], now)
        if keypoints is None:
            self.missed += 1
            if self.missed >= self.MISSED_FRAMES and now > self.shown_until:
                self.clear()
            return
        # A new hand fills the whole window, so there is no 30 frame wait
        self.window = (self.window or [keypoints] * SEQUENCE_LENGTH)[1:] + [keypoints]
        self.missed = 0
        if now < self.shown_until:
            return
        scores = self.score([self.window])
        if scores is None:      # no model yet
            return
        scores = scores[0].copy()
        scores[MOVING_LETTERS] = 0      # J and Z only count as whole movements
        best = self.rank(scores)
        self.recent = (self.recent + [best])[-self.STABLE_FRAMES:]
        steady = self.recent == [best] * self.STABLE_FRAMES and not self.motion.fast
        self.letter = LETTERS[best] if steady and scores[best] > self.THRESHOLD else None

    def rank(self, scores):
        order = np.argsort(scores)[::-1][:self.TOP_N]
        self.top = [{'label': LETTERS[i], 'confidence': float(scores[i])} for i in order]
        return int(order[0])

    def read_movement(self, frames, now):
        scores = self.score([frames])
        if scores is None:
            return
        scores = scores[0]
        best = int(np.argmax(scores))
        found = best in MOVING_LETTERS and scores[best] > self.THRESHOLD
        self.moves += 1
        self.move = {'id': self.moves, 'letter': LETTERS[best] if found else None,
                     'paths': {letter: path_score(frames, letter) for letter in MOVING}}
        if found:
            self.rank(scores)
            self.letter, self.recent = LETTERS[best], []
            self.shown_until = now + self.SHOW_MOVE
