# ML for Sign Language

Train a small neural network to recognize hand signs from MediaPipe's
21 hand landmarks, then sign a sentence and watch a live caption build up
word by word.

## What's here

| File | What it does |
|---|---|
| `sign_trainer_train.py` | PART A — the full trainer: record signs, train on a folder or the Kaggle A–Z dataset, tune the network, export weights |
| `sign_trainer_demo.py` | PART B — the live interpreter: hold a sign steady to commit a letter |
| `sign_trainer_cell.py` | PART A + interpreter merged into one cell (used by the local runner) |
| `run_asl_model.py` | Run an exported `.pt` model locally with your webcam — no Colab |
| `run_trainer_locally.py` | Run the whole trainer on your computer in a browser tab |
| `Sign_Language_Trainer.ipynb` | The ready-to-upload Colab notebook (3 cells) |
| `Hand_Landmarks_in_Colab.ipynb` | Basic hand-landmark detection — the starting point |

## Quick start (Colab)

Upload `Sign_Language_Trainer.ipynb` to Colab and run the cells in order:
setup → train (menu) → demo.

## Quick start (local)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch mediapipe opencv-python joblib scikit-learn pandas matplotlib
python run_trainer_locally.py
```

Then open the browser tab it starts and follow the menu. Folder paths get
typed in the terminal; everything else happens in the browser.

## How it works

MediaPipe's HandLandmarker turns each frame into 63 numbers
(21 landmarks × x, y, z). A small PyTorch MLP classifies each frame on
its own — no CNN. A plain stability rule adds a sign to the sentence once
the same prediction is held steady for a few frames in a row, so you sign
letter by letter and watch the caption fill in. Train `SPACE` to insert a
space between words, `DEL` to delete the last letter, and `NOTHING` as a
neutral/resting sign.
