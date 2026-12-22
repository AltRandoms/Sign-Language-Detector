# ASL Sign Language Detector

A web app that reads the American Sign Language alphabet from a webcam. MediaPipe finds the hand, an LSTM reads the letter, and the app helps you spell words, practice signs and train the model on your own hand.

![Spelling A, S, L](docs/media/spelling.gif)

## Overview
- **Detect**: hold a sign to add its letter to a word. The five most likely letters are shown as you sign.
- **Practice**: copy the sign on screen in rounds of eight letters.
- **Train**: take photos, remove bad ones and retrain the model from the browser. The app says when the picture is too dark, too bright, blurry or off center.
- **J and Z**: these two are drawn in the air, so the app follows the whole movement and scores its path.
- **Accessibility**: word suggestions, spoken letters and words, left-handed mode, larger text, high contrast and reduced motion.

![Drawing J and Z](docs/media/j-and-z.gif)

<details>
<summary>More screenshots</summary>

| | |
|---|---|
| ![Train page](docs/media/train.png) | ![Settings](docs/media/settings.png) |
| ![Light theme](docs/media/light-theme.png) | |

</details>

The images show recorded hand points instead of a camera picture.

## Built With
Python · OpenCV · MediaPipe · TensorFlow/Keras · Flask · NumPy · dtaidistance · wordfreq · HTML/CSS/JavaScript

## Installation
You need Python 3.12 and a webcam. It was built and tested on Windows 11.

```bash
git clone https://github.com/AltRandoms/Sign-Language-Detector.git
cd Sign-Language-Detector
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
```bash
python "PY code/App_Flask.py"
```
Open `http://127.0.0.1:5000` in your browser.

### Train your first model
No photos or trained model are included, so the app has to learn your hand first.

1. Open **Train**, pick a letter and turn on the camera.
2. Click **Take 10 photos** and tilt your hand a little between them. Two or three rounds per letter work best.
3. Repeat for the other letters. Any letter with fewer than 10 photos is left out.
4. Click **Retrain model**. With the full alphabet it takes a minute or two.

J and Z don't need recordings. The app makes examples by moving your I and D hands, and your own recordings make them more accurate.

### Without the browser
```bash
python "PY code/trainmodel.py"   # train from the terminal
python "PY code/app.py"          # detect in a desktop window
```

## How It Works
```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe<br>21 hand points]
    B --> C{Is the hand<br>drawing?}
    C -->|no| D[Last 30 frames]
    C -->|yes| E[Whole movement,<br>resized to 30 frames]
    D --> F[LSTM]
    E --> F
    F --> G[Letter]
```

- Points are measured from the wrist and divided by the hand size, so it doesn't matter where the hand is or how close.
- A letter only counts after six readings in a row agree with a score above 80%.
- For J and Z, dynamic time warping compares the drawn path with the real letter.
- One in five samples is kept out of training to test the model. A new model is only saved if it doesn't score clearly lower than the old one.

## Results
From a model trained on about 30 photos per letter of one person's hand:

| Test | Correct |
|---|---|
| 146 samples kept out of training | 100% |
| The same signs, 10 frames after switching from another letter | 99.3% |
| Simulated movements, including J and Z | 96.9% |

The test photos show the same hand as the training photos, so expect lower scores for other people until they add their own.

## Project Structure
```
PY code/
  App_Flask.py    Web app
  app.py          Desktop window
  function.py     Hand tracking and model loading
  reader.py       Turns hand points into letters
  motion.py       J and Z
  samples.py      Training photos and recordings
  trainmodel.py   Model and training
  words.py        Word suggestions
  static/         Styles, scripts and hand drawings
  templates/      The page
docs/media/       Images for this README
```

## Notes
- The camera picture is processed on your computer and never uploaded. Photos, recordings and models are listed in `.gitignore`, so they stay out of commits.
- The page loads its font from Google Fonts. Without internet it uses a system font.
- Only one app can use the webcam at a time.

## Acknowledgements
Based on the [Real-Time Sign Language Detection](https://www.youtube.com/@pianalytixofficial) tutorial by **PiAnalytix**, who made the original concept and code. This version adds the full alphabet, the web app, training in the browser, J and Z, and the accessibility settings.

Icons from [Lucide](https://lucide.dev) (ISC License).

## License
For personal education. The original tutorial and concept belong to PiAnalytix.
