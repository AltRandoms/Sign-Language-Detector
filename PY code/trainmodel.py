"""Trains the LSTM and saves the new model, unless it scores clearly lower."""
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import keras
import numpy as np
from keras.layers import LSTM, Dense
from keras.models import Sequential

from function import (DATA_PATH, INFO_PATH, LETTERS, MODEL_PATH, PROJECT_DIR,
                      SEQUENCE_LENGTH, WEIGHTS_PATH, hand_shape, has_model, load_model)
from motion import MOVING, examples
from samples import numbers, read_new_photos

EPOCHS = 160
MIN_SAMPLES = 10   # letters with fewer are left out
MOVING_LABELS = [LETTERS.index(letter) for letter in MOVING]
BACKUP_PATH = os.path.join(PROJECT_DIR, 'previous-model', 'before-last-training')


def load_recording(folder):
    """The 30 frames of one recording, or None if any of them is missing or empty."""
    paths = [os.path.join(folder, f'{i}.npy') for i in range(SEQUENCE_LENGTH)]
    if not all(os.path.exists(p) for p in paths):
        return None
    frames = np.array([np.load(p) for p in paths], np.float32)
    return frames.reshape(SEQUENCE_LENGTH, 21, 3) if frames.any(axis=1).all() else None


def load_samples():
    """Every usable recording, its letter, and whether it is kept for testing.
    J and Z can have fewer samples, because examples are made for them."""
    samples, labels, testing = [], [], []
    for index, letter in enumerate(LETTERS):
        folder = os.path.join(DATA_PATH, letter)
        names = sorted(numbers(letter)[1])
        with ThreadPoolExecutor(8) as pool:   # thousands of small files
            loaded = pool.map(load_recording, [os.path.join(folder, str(n)) for n in names])
        found = [(frames, n % 5 == 0) for n, frames in zip(names, loaded) if frames is not None]
        if len(found) < MIN_SAMPLES and letter not in MOVING:
            print(f'{letter}: only {len(found)} samples, left out')
            continue
        for frames, test in found:
            samples.append(frames), labels.append(index), testing.append(test)
    if len(set(labels) - set(MOVING_LABELS)) < 2:
        raise SystemExit(f'Add at least {MIN_SAMPLES} samples each for two letters first')
    return np.array(samples, np.float32), np.array(labels), np.array(testing)


def turn(windows, degrees):
    """Rotates each hand around its wrist."""
    a = np.radians(degrees)[:, None, None]
    ratio = 300 / 360   # the hand area is taller than it is wide
    wrist = windows[:, :, :1]
    x, y, z = np.moveaxis(windows - wrist, -1, 0)
    y = y / ratio
    turned = np.stack([x * np.cos(a) - y * np.sin(a), (x * np.sin(a) + y * np.cos(a)) * ratio, z], -1)
    return turned + wrist


def vary(samples, rng, new_frames=None, degrees=12, drift=.15, noise=.004):
    """Tilts, moves and shakes samples a little. Half of them start on another sign, so
    the model learns to follow the newest one."""
    n = len(samples)
    windows = turn(samples, rng.uniform(-degrees, degrees, n))
    before = turn(samples[rng.integers(0, n, n)], rng.uniform(-degrees, degrees, n))
    if new_frames is None:
        new_frames = np.where(rng.random(n) < .5, SEQUENCE_LENGTH, rng.integers(8, SEQUENCE_LENGTH, n))
    old = np.arange(SEQUENCE_LENGTH)[None] < SEQUENCE_LENGTH - np.broadcast_to(new_frames, n)[:, None]
    windows = np.where(old[:, :, None, None], before, windows)
    steps = np.linspace(0, 1, SEQUENCE_LENGTH)[None, :, None, None]
    windows = windows + steps * rng.uniform(-drift, drift, (n, 1, 1, 3)) * [1, 1, 0]
    return windows + rng.normal(0, noise, windows.shape)


def build_model():
    return Sequential([
        keras.Input((SEQUENCE_LENGTH, 63)),
        LSTM(64, return_sequences=True, activation='relu'),
        LSTM(128, return_sequences=True, activation='relu'),
        LSTM(64, activation='relu'),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(len(LETTERS), activation='softmax'),
    ])


def test(score, samples, labels):
    """Accuracy on samples the model hasn't seen: as recorded, 10 frames after
    switching signs, and with movement."""
    rng = np.random.default_rng(0)
    answers = score(samples).argmax(1)
    held = answers == labels
    still = ~np.isin(labels, MOVING_LABELS)
    changed = score(vary(samples[still], rng, new_frames=10)).argmax(1) == labels[still]
    moves, names = examples(samples[still], labels[still], rng, 60)
    moved = score(moves).argmax(1)
    # Other movements only have to stay out of J and Z
    right = np.where(np.isin(names, MOVING_LABELS), moved == names, ~np.isin(moved, MOVING_LABELS))
    letters = {LETTERS[i]: round(float(held[labels == i].mean()), 2) for i in np.unique(labels)}
    mixed = [f'{LETTERS[a]} read as {LETTERS[b]}' for a, b in zip(labels, answers) if a != b]
    return {'held': round(float(held.mean()), 3), 'changed': round(float(changed.mean()), 3),
            'movement': round(float(right.mean()), 3),
            'tested': len(labels), 'letters': letters, 'mixed': sorted(set(mixed))}


def train(report):
    keras.utils.set_random_seed(1)
    rng = np.random.default_rng(1)
    samples, labels, testing = load_samples()
    x, y = samples[~testing], labels[~testing]
    still = ~np.isin(y, MOVING_LABELS)
    clips, clip_labels = x[~still], y[~still]
    x, y = x[still], y[still]
    report(message=f'Learning from {len(x) + len(clips)} samples', step=0, total=EPOCHS)

    model = build_model()
    model.compile(keras.optimizers.Adam(1e-3, clipnorm=1.0), 'sparse_categorical_crossentropy')
    for epoch in range(EPOCHS):
        if epoch == int(EPOCHS * .7):
            model.optimizer.learning_rate = 2e-4
        moves, names = examples(x, y, rng, 60)
        windows, answers = [vary(x, rng), vary(x, rng), moves], [y, y, names]
        if len(clips):   # real recordings are repeated more than made ones
            pick = rng.integers(0, len(clips), 80)
            windows.append(turn(clips[pick], rng.uniform(-12, 12, 80)) + rng.normal(0, .004, (80, SEQUENCE_LENGTH, 21, 3)))
            answers.append(clip_labels[pick])
        model.fit(hand_shape(np.concatenate(windows)), np.concatenate(answers), batch_size=64, verbose=0)
        if (epoch + 1) % 4 == 0:
            report(step=epoch + 1, total=EPOCHS)

    result = test(lambda w: model.predict(hand_shape(w), verbose=0), samples[testing], labels[testing])
    return model, result, (samples[testing], labels[testing])


def save(model, result):
    """Backs up the current model, then replaces it."""
    os.makedirs(BACKUP_PATH, exist_ok=True)
    paths = (MODEL_PATH, WEIGHTS_PATH, INFO_PATH)
    if has_model():
        for path in paths:
            shutil.copy2(path, BACKUP_PATH)
    # Written next to the old files first, so stopping halfway can't break them
    new = [os.path.join(PROJECT_DIR, 'new-' + os.path.basename(path)) for path in paths]
    with open(new[0], 'w') as f:
        f.write(model.to_json())
    model.save(new[1])
    with open(new[2], 'w') as f:
        json.dump({'trained': date.today().isoformat(), **result}, f, indent=2)
    for source, target in zip(new, paths):
        os.replace(source, target)


def is_good_enough(new, current):
    """Allows a slightly lower score, since one test photo can make that difference."""
    return new['held'] >= current['held'] - .01 and new['changed'] >= current['changed'] - .02 \
        and new['movement'] >= current['movement'] - .03


def main(report):
    report(message='Reading new photos')
    read_new_photos()
    report(message='Loading samples')
    model, result, held_out = train(report)
    report(message='Comparing with the current model')
    current = test(load_model(), *held_out) if has_model() else None
    saved = current is None or is_good_enough(result, current)
    if saved:
        save(model, result)
    report(message='New model saved' if saved else 'Current model kept, the new one scored lower',
           result={'new': result, 'current': current, 'saved': saved})


if __name__ == '__main__':
    # The web app reads one line of JSON per update
    as_json = '--json' in sys.argv
    main(lambda **update: print(json.dumps(update) if as_json else
                                ', '.join(f'{k} {v}' for k, v in update.items()), flush=True))
