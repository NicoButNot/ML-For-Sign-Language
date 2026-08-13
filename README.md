# ML for Sign Language

Train a small neural network to recognize hand signs from MediaPipe's
21 hand landmarks, then sign a sentence and watch a live caption build up
word by word — all on your own computer.

## What's here

| File | What it does |
|---|---|
| `run_trainer_locally.py` | The main app. Starts a browser tab with the whole trainer: record signs, train on a folder or the Kaggle A–Z dataset, tune the network, export weights, and interpret live |
| `sign_trainer.py` | The trainer logic + UI that `run_trainer_locally.py` serves (kept separate so the model code stays in one readable file) |
| `run_asl_model.py` | Run an exported `.pt` model with your webcam — no browser, no training, just inference |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch mediapipe opencv-python joblib scikit-learn pandas matplotlib
python run_trainer_locally.py
```

A browser tab opens with the menu. Folder paths get typed in the terminal;
everything else happens in the browser. `Ctrl+C` stops it.

Once you've trained and exported a model, run just the interpreter:

```bash
python run_asl_model.py
```

## How it works

MediaPipe's HandLandmarker turns each frame into 63 numbers
(21 landmarks × x, y, z). A small PyTorch MLP classifies each frame on
its own — no CNN. A plain stability rule adds a sign to the sentence once
the same prediction is held steady for a few frames in a row, so you sign
letter by letter and watch the caption fill in.

Signs are mapped to what they mean while you type:

- `A`–`Z` — the letters themselves
- `SPACE` — inserts a real space between words
- `DEL` — deletes the last letter
- `NOTHING` — a neutral/resting sign, ignored

Lower your hand between repeated letters to sign words like "apple".
