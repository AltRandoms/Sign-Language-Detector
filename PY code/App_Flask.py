"""The web app. Run it, then open http://127.0.0.1:5000"""
import atexit
import json
import os
import subprocess
import sys
import threading

import cv2
from flask import Flask, Response, abort, jsonify, render_template, request, send_file

import samples
from function import (crop, draw_hand, extract_keypoints, has_model, load_model,
                      mediapipe_detection, mp_hands)
from reader import SignReader
from words import suggest

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # room for a batch of photos

VIEW_SCALE = 2.4
LINE_COLORS = {"light": (0, 200, 255), "dark": (105, 178, 222)}  # BGR

score = load_model() if has_model() else None
lock = threading.Lock()
feed_id = 0            # changing it stops the running camera feed
settings = {
    "points": True,
    "trail": True,      # line behind the fingertip
    "moves": True,      # J and Z
    "left": False,
    "theme": "dark",
}
taker = None           # only set while the Train page is open


def blank_state(camera="off"):
    return {"camera": camera, "hand": False, "frames": 0, "letter": None, "top": [],
            "moving": False, "move": None, "capture": None, "model": score is not None}


state = blank_state()


def generate_frames(my_id):
    global state

    def publish(new_state):
        global state
        with lock:
            if my_id == feed_id:
                state = new_state

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # avoids lag
    # Looked up on every call, so a retrained model is used right away
    reader = SignReader(lambda signs: score(signs) if score else None)
    ended = "off"

    try:
        with mp_hands.Hands(
                model_complexity=0,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5) as hands:
            while my_id == feed_id:
                ret, frame = cap.read()
                if not ret:
                    ended = "error"
                    break

                now = dict(settings)
                area = crop(frame)
                if now["left"]:   # mirrored, a left hand looks like a right hand
                    area = cv2.flip(area, 1)
                reader.read_moves = now["moves"]
                keypoints = extract_keypoints(mediapipe_detection(area, hands))
                reader.read(keypoints)
                reading = {"camera": "on", "hand": keypoints is not None,
                           "frames": len(reader.window), "letter": reader.letter, "top": reader.top,
                           "moving": reader.motion.moving, "move": reader.move, "capture": None,
                           "model": score is not None}
                photos = taker
                if photos:
                    photos.look(area, keypoints)
                    reading["capture"] = photos.status()
                publish(reading)

                view = cv2.resize(area, None, fx=VIEW_SCALE, fy=VIEW_SCALE,
                                  interpolation=cv2.INTER_CUBIC)
                color = LINE_COLORS[now["theme"]]
                if now["points"] and keypoints is not None:
                    draw_hand(view, keypoints, color)
                trail = [(int(x * view.shape[1]), int(y * view.shape[0])) for x, y in reader.motion.trail()] \
                    if now["trail"] and now["moves"] else []
                for a, b in zip(trail, trail[1:]):
                    cv2.line(view, a, b, color, 9, cv2.LINE_AA)
                if now["left"]:
                    view = cv2.flip(view, 1)
                _, buffer = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 88])
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + buffer.tobytes() + b"\r\n")
    finally:
        cap.release()
        publish(blank_state(ended))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    global feed_id, state
    with lock:
        feed_id += 1
        state = blank_state("starting")
        my_id = feed_id
    return Response(generate_frames(my_id),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/camera/off", methods=["POST"])
def camera_off():
    global feed_id, state
    with lock:
        feed_id += 1
        state = blank_state()
    return jsonify(state)


@app.route("/state")
def get_state():
    return jsonify(state)


@app.route("/settings", methods=["POST"])
def set_settings():
    wanted = request.get_json(force=True)
    for name in ("points", "trail", "moves", "left"):
        if name in wanted:
            settings[name] = bool(wanted[name])
    if wanted.get("theme") in LINE_COLORS:
        settings["theme"] = wanted["theme"]
    return jsonify(settings)


@app.route("/words")
def get_words():
    return jsonify(suggest(request.args.get("start", "")[:20]))


@app.before_request
def only_this_page():
    # Stops other websites from changing or deleting samples
    origin = request.headers.get("Origin")
    if request.method == "POST" and origin and origin != request.host_url.rstrip("/"):
        abort(403)


def known(letter):
    if letter not in samples.LETTERS:
        abort(404)
    return letter


@app.route("/capture", methods=["POST"])
def set_capture():
    """Checks the hand for a letter and records samples while "on" is true."""
    global taker
    wanted = request.get_json(force=True)
    taker = samples.taker_for(known(wanted["letter"]), bool(wanted.get("on"))) if wanted.get("letter") else None
    return jsonify(ok=True)


@app.route("/samples")
def get_counts():
    return jsonify(samples.count_samples())


@app.route("/samples/<letter>", methods=["GET", "POST"])
def letter_samples(letter):
    known(letter)
    failed = []
    if request.method == "POST":
        if letter in samples.MOVING:
            abort(404)   # photos can't show movement
        for file in request.files.getlist("photos"):
            problem = samples.add_photo(letter, file.read())
            if problem:
                failed.append(f"{file.filename}: {problem}")
    return jsonify(samples=samples.list_samples(letter), failed=failed)


@app.route("/samples/<letter>/<int:number>.png")
def get_photo(letter, number):
    path = samples.photo_path(known(letter), number)
    return send_file(path, max_age=3600) if os.path.exists(path) else abort(404)


@app.route("/samples/<letter>/<int:number>/<action>", methods=["POST"])
def move_sample(letter, number, action):
    if action not in ("remove", "restore"):
        abort(404)
    samples.move_sample(known(letter), number, remove=action == "remove")
    return jsonify(samples=samples.list_samples(letter), failed=[])


training = {"running": False}
training_process = None


def follow_training(process):
    """Follows the output of trainmodel.py and loads the new model at the end."""
    global score
    other = ""
    for line in process.stdout:
        try:
            update = json.loads(line)
        except ValueError:
            other = line.strip() or other
            continue
        if update.get("result", {}).get("saved"):
            score = load_model()
        training.update(update)
    process.wait()
    if "result" not in training and not training.get("stopped"):
        training["error"] = other or "Training ended early."
    training["running"] = False


@app.route("/training")
def get_training():
    return jsonify(training)


@app.route("/training/start", methods=["POST"])
def start_training():
    global training, training_process
    with lock:
        if not training["running"]:
            # Runs separately, so the camera stays smooth
            training = {"running": True, "message": "Starting"}
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trainmodel.py")
            training_process = subprocess.Popen(
                [sys.executable, script, "--json"], text=True, encoding="utf-8", errors="replace",
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            threading.Thread(target=follow_training, args=(training_process,), daemon=True).start()
    return jsonify(training)


@app.route("/training/stop", methods=["POST"])
def stop_training():
    if training["running"]:
        training.update(stopped=True, message="Training stopped. The current model is unchanged")
        training_process.terminate()
    return jsonify(training)


@atexit.register
def end_training():
    if training_process and training_process.poll() is None:
        training_process.terminate()


if __name__ == "__main__":
    app.run(debug=False)
