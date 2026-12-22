"""J and Z: following the hand, scoring its path and making training examples.

Everything is seen from the camera, so a right hand draws both letters mirrored.
"""
import numpy as np
from dtaidistance import dtw_ndim

from function import BOTTOM, LEFT, LETTERS, RIGHT, SEQUENCE_LENGTH, TOP

MOVING = ('J', 'Z')
PIXELS = np.array([RIGHT - LEFT, BOTTOM - TOP, RIGHT - LEFT])
INDEX, MIDDLE, PINKY = 8, 12, 20   # fingertips


def draw(letter, width=1., end=.75):
    """The ideal path of a letter. Width and end vary the hook of the J."""
    if letter == 'Z':
        return np.array([[.85 * width, 0], [0, 0], [.85 * width, 1], [0, 1]])
    turn = np.radians(np.linspace(180, 0, 12))
    hook = np.stack([.28 * width * (1 + np.cos(turn)), .95 + .25 * np.sin(turn)], 1)
    return np.array([[0, 0], [0, .9], *hook, [.56 * width, end]])


def along(path, places):
    """Points along a path, where 0 is the start and 1 is the end."""
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return np.stack([np.interp(places * lengths[-1], lengths, path[:, i]) for i in range(2)], -1)


def reach(points):
    """Hand size in pixels, from the wrist to the farthest point."""
    pixels = points * PIXELS
    return np.linalg.norm(pixels - pixels[0], axis=1).max() + 1e-6


def drawing_tip(points):
    """The one raised fingertip that could draw a J or Z, if there is one."""
    pixels = (points * PIXELS)[:, :2]
    far = np.linalg.norm(pixels - pixels[0], axis=1)
    if far[MIDDLE] > far[MIDDLE - 2] * 1.1:
        return None
    tip = PINKY if far[PINKY] / far[PINKY - 3] > far[INDEX] / far[INDEX - 3] else INDEX
    return tip if far[tip] > far[tip - 3] * 1.35 else None


class MotionTracker:
    """Collects a movement and returns it once the hand stops.

    The hand has to hold a J or Z shape first, so waving around doesn't count.
    """
    START, STOP = .55, .3         # speed, in hand sizes per second
    PAUSE = .3                    # seconds of rest that end a movement
    SHORTEST, LONGEST = .35, 5
    HELD = 5                      # frames the starting shape must be seen
    JUMP = 12                     # anything faster is a tracking glitch
    TRAVEL = .8                   # shortest path, in hand sizes

    def __init__(self):
        self.tips = []            # raised fingertip in recent frames
        self.clear()

    def clear(self):
        self.frames, self.times = [], []
        self.tip, self.jumps, self.unclear = None, 0, 0
        self.moving, self.still_since = False, None
        self.fast = False

    def speed(self):
        now = self.times[-1]
        first = next(i for i, t in enumerate(self.times) if t >= now - .13)
        if now - self.times[first] < .05:
            return 0
        moved = (self.frames[-1] - self.frames[first])[[0, INDEX, PINKY]] * PIXELS
        return np.linalg.norm(moved[:, :2], axis=1).max() / reach(self.frames[-1]) / (now - self.times[first])

    def add(self, points, now):
        if self.times and now - self.times[-1] > .5:
            self.clear()
        if points is None:
            # The hand may leave the frame right after signing
            return self.finish(self.times[-1]) if self.moving and now - self.times[-1] > .2 else None
        tip = drawing_tip(points)
        if self.moving and self.tip:
            step = np.linalg.norm((points - self.frames[-1])[[0, self.tip], :2] * PIXELS[:2], axis=1).max()
            if step / reach(points) > self.JUMP * max(now - self.times[-1], 1 / 30):
                self.jumps += 1
                if self.jumps > 4:
                    self.clear()
                return None
            self.jumps = 0
            self.unclear += tip != self.tip
        self.frames.append(points)
        self.times.append(now)
        speed = self.speed()
        self.fast = bool(speed > self.START)
        if not self.moving:
            while self.times[0] < now - .2:
                del self.times[0], self.frames[0]
            self.moving = bool(speed > self.START)
            self.still_since = None
            if self.moving:
                self.tip = self.held_tip()
                self.tips = []
            else:
                self.tips = (self.tips + [tip])[-12:]
            return None
        if not self.tip and speed < self.START:
            self.clear()          # just the hand arriving
            self.frames, self.times, self.tips = [points], [now], [tip]
            return None
        if speed > self.STOP:
            self.still_since = None
        elif self.still_since is None:
            self.still_since = now
        elif now - self.still_since > self.PAUSE:
            return self.finish(self.still_since)
        if now - self.times[0] > self.LONGEST:
            self.clear()

    def held_tip(self):
        """The fingertip that was up most of the time before the hand moved."""
        for tip in (INDEX, PINKY):
            if self.tips.count(tip) >= max(self.HELD, len(self.tips) * .6):
                return tip

    def finish(self, end):
        tip, unclear = self.tip, self.unclear / len(self.frames)
        kept = [i for i, t in enumerate(self.times) if t <= end]
        times, frames = np.array(self.times)[kept], np.array(self.frames)[kept]
        self.clear()
        if not tip or unclear > .7 or len(times) < 6 or times[-1] - times[0] < self.SHORTEST:
            return None
        travel = np.linalg.norm(np.diff(frames[:, tip, :2] * PIXELS[:2], axis=0), axis=1).sum()
        if travel / np.median([reach(f) for f in frames]) < self.TRAVEL:
            return None
        return evenly(frames, times), float(times[-1] - times[0])

    def trail(self):
        """Where the fingertip has been since the movement started."""
        return [f[self.tip, :2] for f in self.frames] if self.moving and self.tip else []


def evenly(frames, times):
    """Stretches a movement to 30 frames, so speed doesn't matter."""
    steps = np.linspace(times[0], times[-1], SEQUENCE_LENGTH)
    flat = frames.reshape(len(frames), -1)
    return np.stack([np.interp(steps, times, column) for column in flat.T], 1).reshape(SEQUENCE_LENGTH, 21, 3)


def centered(path):
    path = path - (path.min(0) + path.max(0)) / 2
    return path / (np.ptp(path, axis=0).max() + 1e-6)


def drawn_path(frames, letter):
    return frames[:, PINKY if letter == 'J' else INDEX, :2] * PIXELS[:2]


def path_score(frames, letter):
    """How close a path is to the letter, from 0 to 1.

    Dynamic time warping lines the two paths up first, so slowing down in a corner
    doesn't lower the score.
    """
    drawn = centered(drawn_path(frames, letter)).astype(np.double)
    ideals = [along(draw(letter, width), np.linspace(0, 1, SEQUENCE_LENGTH)) for width in (.8, 1.2, 1.8)]
    distance = min(dtw_ndim.distance(drawn, centered(ideal).astype(np.double)) for ideal in ideals)
    return float(np.clip(1.15 - distance / np.sqrt(SEQUENCE_LENGTH) / .3, 0, 1))


def move_hand(still, path, tip, rng, turning=0.):
    """Moves a still hand so its fingertip follows a path, over 30 frames."""
    points = still * PIXELS
    hand = points - points[0]
    size = np.linalg.norm(hand, axis=1).max()
    # Uneven speed, with a short rest at both ends
    pace = np.interp(np.arange(SEQUENCE_LENGTH), np.linspace(0, SEQUENCE_LENGTH, 7), rng.uniform(.4, 1.6, 7))
    place = np.cumsum(pace) - pace[0]
    a, b = rng.uniform(-.02, .35), rng.uniform(.8, 1.02)
    place = np.clip((place / place[-1] - a) / (b - a), 0, 1)
    slant = rng.uniform(-.25, .25)
    target = along(centered(path) * rng.uniform(.8, 1.2, 2), place)
    target = target @ [[np.cos(slant), np.sin(slant)], [-np.sin(slant), np.cos(slant)]] * size * rng.uniform(.4, 1.5)
    target -= target[0]
    # The wrist does part of the movement and the arm does the rest
    lean = np.arcsin(np.clip(rng.uniform(0, .7) * target[:, 0] / size, -.9, .9))
    roll = turning * np.clip((place - .4) / .6, 0, 1)
    x = hand[None, :, 0] * np.cos(roll)[:, None] + hand[None, :, 2] * np.sin(roll)[:, None]
    z = hand[None, :, 2] * np.cos(roll)[:, None] - hand[None, :, 0] * np.sin(roll)[:, None]
    y = np.broadcast_to(hand[:, 1], x.shape)
    c, s = np.cos(lean)[:, None], np.sin(lean)[:, None]
    frames = np.stack([x * c - y * s, x * s + y * c, z], -1)
    wrist = target - (frames[:, tip, :2] - hand[tip, :2])
    frames[:, :, :2] += wrist[:, None] + points[0, :2]
    return frames / PIXELS


def examples(recordings, labels, rng, count):
    """Makes J from I hands and Z from D hands. Wrong movements are added under their
    own letter, so the model learns that moving isn't enough."""
    stills = recordings[:, 0]
    known = set(labels.tolist())
    I, D, J, Z = (LETTERS.index(l) for l in 'IDJZ')
    made, names = [], []

    def add(still, path, tip, name, turning=0.):
        made.append(move_hand(still, path, tip, rng, turning))
        names.append(name)

    pick = lambda letter: stills[rng.choice(np.flatnonzero(labels == letter))]
    for _ in range(count):
        if I in known:
            # Half of them turn the wrist, as some signers do
            add(pick(I), draw('J', rng.uniform(.6, 2.2), rng.uniform(.55, .95)), PINKY, J,
                rng.uniform(0, 2.6) * (rng.random() < .5))
        if D in known:
            add(pick(D), draw('Z', rng.uniform(.7, 1.5)), INDEX, Z)
        for letter, wrong in ((I, 'Z'), (D, 'J'), (rng.choice(labels), None), (I, None), (D, None)):
            if letter not in known:
                continue
            corners = np.cumsum(rng.normal(0, 1, (rng.integers(2, 4), 2)), 0)
            add(pick(letter), draw(wrong) if wrong and rng.random() < .7 else corners,
                rng.choice([INDEX, PINKY]), letter)
    made = np.array(made)
    return made + rng.normal(0, .004, made.shape), np.array(names)
