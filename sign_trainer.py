# ==============================================================
#  SIGN LANGUAGE TRAINER — the app
#  --------------------------------
#  Same MediaPipe hand detection as the basic landmark notebook,
#  but this one can LEARN. A menu drives everything:
#
#    Record my signs       -> webcam photos per sign, saved as a
#                             dataset file (my_signs.csv)
#    Train on my signs     -> trains an MLP on your recordings
#    Train on a folder     -> point at a folder of photos where
#                             each subfolder is one sign (A/, 1/,
#                             hello/) and train on all of it
#    Train on Kaggle A-Z   -> downloads the ASL alphabet dataset
#                             (raw hand photos, A–Y) and trains
#                             on that instead
#    Network settings      -> change the hidden layers / neurons
#                             from a form (no code editing)
#    Download my model     -> save asl_model.pkl to your computer
#    Export as .pt         -> save a PyTorch copy (run_asl_model.py)
#    Live interpreter      -> sign letters; each one is added to
#                             the sentence once it stays the same
#                             a few frames in a row
#
#  Every training run also prints:
#    - test accuracy + per-sign report
#    - a confusion matrix
#    - the most confused pairs (true -> predicted)
#    - a small experiment showing how the "hold steady" threshold
#      changes what gets committed
#
#  This module is meant to be launched by run_trainer_locally.py,
#  which serves a browser UI and streams webcam frames back here.
# ==============================================================

# ==============================================================
#  PART 0 — IMPORTS
# ==============================================================
import base64          # for turning image bytes into text
import csv             # for saving the recorded dataset
import io              # for reading an uploaded ZIP from memory
import json            # for talking to the JavaScript UI
import os              # for checking that files exist
import threading       # live interpreter frames arrive on another thread
import time            # for timing how fast detection is
import zipfile         # for unzipping a folder you upload

import cv2             # OpenCV: reading and editing images
import joblib          # for saving/loading the trained model
import kagglehub       # for downloading the Kaggle ASL dataset
import mediapipe as mp # Google's hand-landmark model
import numpy as np     # for math on the landmark coordinates
import pandas as pd    # for reading dataset CSV files
import matplotlib.pyplot as plt

from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch            # PyTorch — the neural net is trained with torch now
import torch.nn as nn

from IPython.display import HTML, Javascript, clear_output, display
from google.colab import files          # for uploading a ZIP of your data
from google.colab.output import eval_js  # for running JavaScript

# -------- things you might want to tweak --------
MY_SIGNS = ["A", "B", "C", "D", "E"]   # signs to record (letters or words)
SAMPLES_PER_SIGN = 15                  # photos per sign when recording
STABILITY = 3                          # frames a sign must be steady before it commits
MIRROR_AUGMENT = True                  # add a flipped copy of every sample (teaches both hands)
MY_SIGNS_FILE = "my_signs.csv"         # where your recordings are saved
MODEL_FILE = "asl_model.pkl"           # where the trained model is saved
TORCH_FILE = "asl_model.pt"            # PyTorch copy, for running on your computer
KAGGLE_DATASET = "dorukdemirci/asl-alphabet-dataset"  # raw ASL hand photos (A–Y)

# -------- the neural network (the part you'll tune the most) --------
# One number per hidden layer = how many neurons that layer has.
#   [128, 64]        -> two hidden layers: 128 neurons, then 64
#   [64]             -> one hidden layer of 64 neurons (simpler, trains faster)
#   [256, 128, 64]   -> three hidden layers (bigger, slower, can learn more)
HIDDEN_LAYERS = [128, 64]   # <-- change the architecture here
MAX_ITER = 300              # max training epochs (more = longer, can help)
LEARNING_RATE = 0.001       # optimizer step size (0.001 is a safe default)
AUTO_DOWNLOAD_MODEL = True  # after training, save a copy of the model to your computer

# Where the Network settings form saves its choices, so they survive
# re-running the app (and even a runtime restart).
SETTINGS_FILE = "network_settings.json"


def _load_saved_settings():
    """If you saved settings from the settings form, use them instead of the
    defaults above. This runs every time the app runs, so your choice
    is never lost when you re-run or restart."""
    global HIDDEN_LAYERS, MAX_ITER, LEARNING_RATE
    if not os.path.exists(SETTINGS_FILE):
        return
    try:
        with open(SETTINGS_FILE) as f:
            saved = json.load(f)
        layers = [int(h) for h in saved.get("hidden_layers", [])]
        if layers and all(n >= 1 for n in layers) and len(layers) <= 6:
            HIDDEN_LAYERS = layers
        if int(saved.get("max_iter", MAX_ITER)) >= 1:
            MAX_ITER = int(saved["max_iter"])
        if float(saved.get("learning_rate", LEARNING_RATE)) > 0:
            LEARNING_RATE = float(saved["learning_rate"])
        print(f"Loaded saved network settings: "
              f"63 → {' → '.join(str(h) for h in HIDDEN_LAYERS)} → signs "
              f"(max_iter={MAX_ITER}, lr={LEARNING_RATE})")
    except Exception as error:
        print("Couldn't read saved network settings:", error)


_load_saved_settings()

# ==============================================================
#  PART 1 — MAKE SURE THE MEDIAPIPE MODEL IS AROUND (cached)
#  ---------------------------------------------
#  hand_landmarker.task is MediaPipe's hand-finding model. If it's
#  missing (a fresh checkout) we grab it ourselves, once. After that
#  it's cached here and every re-run just reuses it (no re-download).
# ==============================================================
MODEL_FILE_TASK = "hand_landmarker.task"
TASK_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "hand_landmarker/hand_landmarker/float16/1/"
                  "hand_landmarker.task")


def ensure_hand_model():
    """Make sure hand_landmarker.task exists. Downloads it only once,
    then reuses the cached file on every run."""
    if os.path.exists(MODEL_FILE_TASK) and os.path.getsize(MODEL_FILE_TASK) > 0:
        print(f"MediaPipe model cached ({MODEL_FILE_TASK}) — reusing it.")
        return
    print("Downloading the MediaPipe hand model (only needed once)...")
    try:
        import urllib.request
        urllib.request.urlretrieve(TASK_MODEL_URL, MODEL_FILE_TASK)
        print(f"Downloaded → {MODEL_FILE_TASK} (cached for later runs)")
    except Exception as error:
        print("Couldn't download the MediaPipe hand model:", error)
        print("Check your internet connection, then re-run the app.")
        raise SystemExit(1)  # stop here before anything else breaks


ensure_hand_model()

# ==============================================================
#  PART 2 — CREATE THE HAND LANDMARKER
#  -----------------------------------
#  MediaPipe looks at a photo and finds 21 key points on your
#  hand (joints and fingertips). We look for one hand per photo.
# ==============================================================
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

landmarker = HandLandmarker.create_from_options(
    HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_FILE_TASK),
        running_mode=RunningMode.IMAGE,     # analyze one photo at a time
        num_hands=1,                        # only the first hand found
        min_hand_detection_confidence=0.5,  # ignore uncertain detections
    )
)

# ==============================================================
#  PART 3 — LANDMARK NAMES AND BONES
#  ---------------------------------
#  The 21 landmarks are numbered 0 to 20:
#     0     = wrist
#     1-4   = thumb
#     5-8   = index finger
#     9-12  = middle finger
#     13-16 = ring finger
#     17-20 = pinky
# ==============================================================
LANDMARK_NAMES = [
    "Wrist",          # 0
    "Thumb CMC",      # 1
    "Thumb MCP",      # 2
    "Thumb IP",       # 3
    "Thumb Tip",      # 4
    "Index MCP",      # 5
    "Index PIP",      # 6
    "Index DIP",      # 7
    "Index Tip",      # 8
    "Middle MCP",     # 9
    "Middle PIP",     # 10
    "Middle DIP",     # 11
    "Middle Tip",     # 12
    "Ring MCP",       # 13
    "Ring PIP",       # 14
    "Ring DIP",       # 15
    "Ring Tip",       # 16
    "Pinky MCP",      # 17
    "Pinky PIP",      # 18
    "Pinky DIP",      # 19
    "Pinky Tip",      # 20
]

# Every "bone" connects two landmarks, e.g. (0, 1) = wrist to thumb base
BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (5, 9), (9, 10), (10, 11), (11, 12),   # middle
    (9, 13), (13, 14), (14, 15), (15, 16), # ring
    (13, 17), (17, 18), (18, 19), (19, 20),# pinky
    (0, 17),                               # wrist to pinky (palm edge)
]

# ==============================================================
#  PART 4 — COLORS FOR THE SKELETON
#  ---------------------------------
#  Each finger gets its own color so the skeleton is easy to read.
#  OpenCV uses BGR (blue-green-red) order, which is why these
#  tuples look "reversed" compared to normal RGB.
# ==============================================================
FINGER_COLORS_BGR = {
    "thumb":  (248, 189, 56),
    "index":  (153, 211, 52),
    "middle": (36, 191, 251),
    "ring":   (250, 139, 167),
    "pinky":  (133, 113, 251),
    "palm":   (238, 238, 238),  # the wrist area
}


def finger_of(landmark_number):
    """Which finger does this landmark belong to?"""
    if landmark_number == 0:
        return "palm"  # the wrist is the palm area
    # "Thumb CMC" -> "thumb", "Index MCP" -> "index", etc.
    name = LANDMARK_NAMES[landmark_number]
    return name.split()[0].lower()


# ==============================================================
#  PART 5 — DETECT THE HAND AND NORMALIZE THE LANDMARKS
#  -----------------------------------------------------
#  MediaPipe gives each point as (x, y, z):
#    - x, y are fractions of the image width/height
#    - z is how far the point is from the camera
#
#  We "normalize" the points so they no longer depend on:
#    - WHERE the hand is in the photo   (we move the wrist to (0,0,0))
#    - HOW BIG the hand looks           (we scale so the wrist-to-
#                                        middle-tip distance is 1)
#
#  Result: 21 points x 3 numbers = 63 features. THIS is what the
#  MLP classifier trains on — the same vector for training and
#  for live signing, so what we learn transfers to the webcam.
# ==============================================================
def detect_hand(image_bytes):
    """Returns a dict with the landmarks, or None if no hand was found."""

    # 1. Turn the raw bytes (JPEG/PNG) into an image OpenCV can use
    image_array = np.frombuffer(image_bytes, np.uint8)
    image_bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image_bgr is None:
        return None  # not a readable image

    # 2. MediaPipe wants the image in RGB order
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # 3. Run the model, and time how long it takes
    start = time.perf_counter()
    result = landmarker.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    )
    latency_ms = (time.perf_counter() - start) * 1000.0

    # 4. No hand in the photo? Nothing to report then.
    if not result.hand_landmarks:
        return None

    # 5. Grab the first hand's 21 landmarks as a (21, 3) array
    hand = result.hand_landmarks[0]
    raw = np.array([[point.x, point.y, point.z] for point in hand])

    # 6. Move the wrist (landmark 0) to the origin
    normalized = raw - raw[0]

    # 7. Scale so wrist -> middle fingertip (landmark 12) is length 1
    scale = float(np.linalg.norm(normalized[12]))
    if scale > 1e-6:  # don't divide by zero
        normalized = normalized / scale

    # 8. Is it a left or right hand?
    first_score = result.handedness[0][0] if result.handedness else None
    is_left = bool(
        first_score and "left" in first_score.category_name.lower()
    )

    # 9. Package everything into one dictionary
    return {
        "handedness": "Left" if is_left else "Right",
        "confidence": float(first_score.score) if first_score else 0.0,
        "latency_ms": latency_ms,
        "scale": scale,
        "raw": raw,                       # (21, 3) original points
        "normalized": normalized,         # (21, 3) normalized points
        "features": normalized.flatten(), # (63,) flat list, for ML
        "image_bgr": image_bgr,           # the original photo
    }


# ==============================================================
#  PART 6 — DRAW THE SKELETON ON THE PHOTO
# ==============================================================
def draw_skeleton(image_bgr, raw):
    """Draws colored bones and numbered dots on a copy of the photo."""

    height, width = image_bgr.shape[:2]
    image = image_bgr.copy()

    bone_thickness = max(2, width // 400)
    dot_radius = max(4, width // 130)

    # 1. Draw every bone, colored by the finger it belongs to
    for start_index, end_index in BONES:
        start_point = raw[start_index]
        end_point = raw[end_index]
        color = FINGER_COLORS_BGR[finger_of(end_index)]

        start_px = (int(start_point[0] * width), int(start_point[1] * height))
        end_px = (int(end_point[0] * width), int(end_point[1] * height))
        cv2.line(image, start_px, end_px, color, bone_thickness, cv2.LINE_AA)

    # 2. A thin white line showing the "scale unit" (wrist -> middle tip)
    wrist_px = (int(raw[0][0] * width), int(raw[0][1] * height))
    middle_tip_px = (int(raw[12][0] * width), int(raw[12][1] * height))
    cv2.line(image, wrist_px, middle_tip_px, (255, 255, 255), 1, cv2.LINE_AA)

    # 3. A colored dot + number at every landmark
    for i, point in enumerate(raw):
        x = int(point[0] * width)
        y = int(point[1] * height)
        color = FINGER_COLORS_BGR[finger_of(i)]

        cv2.circle(image, (x, y), dot_radius, color, -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), dot_radius, (10, 10, 10),
                   max(1, dot_radius // 4), cv2.LINE_AA)

        if width > 480:  # only add numbers to big enough photos
            font_size = max(0.4, width / 1400)
            cv2.putText(image, str(i), (x - 6, y - dot_radius - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, font_size,
                        (245, 245, 245), 1, cv2.LINE_AA)

    return image


# ==============================================================
#  PART 6.5 — DARK-MODE STYLING FOR THE JS-BUILT SCREENS
#  ------------------------------------------------------
#  The capture UI, menu, and settings form build their elements with
#  inline styles (light backgrounds, dark text) for light mode. This
#  stylesheet flips them to a dark palette automatically in dark mode
#  — `!important` beats the inline styles.
# ==============================================================
UI_DARK_CSS = """
.sl-ui{font-family:var(--font);color:var(--text);}
.sl-ui *{box-sizing:border-box;}

/* Buttons */
.btn{display:inline-flex;align-items:center;justify-content:center;gap:6px;
  font-size:13px;font-weight:600;padding:8px 14px;border-radius:var(--radius-sm);
  cursor:pointer;border:1px solid var(--border-strong);background:var(--surface);
  color:var(--text);transition:background .12s,border-color .12s;font-family:var(--font);}
.btn:hover{background:var(--surface-2);border-color:var(--text-3);}
.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff;}
.btn.primary:hover{background:var(--accent-hover);border-color:var(--accent-hover);}
.btn:disabled{opacity:.55;cursor:default;}

/* Form fields */
.field{width:100%;padding:9px 11px;border:1px solid var(--border-strong);
  border-radius:var(--radius-sm);background:var(--surface);color:var(--text);
  font-size:13px;font-family:var(--font);transition:border-color .12s,box-shadow .12s;}
.field:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft);}
.field.mono{font-family:var(--mono);}
select.field{cursor:pointer;}
.label{display:block;font-size:11px;font-weight:600;letter-spacing:.04em;
  text-transform:uppercase;color:var(--text-2);margin-bottom:6px;}
.hint{font-size:13px;color:var(--text-2);line-height:1.5;}
.err{color:var(--danger);background:var(--danger-soft);border:1px solid var(--danger);
  border-radius:var(--radius-sm);padding:8px 10px;font-size:12px;line-height:1.4;}
.note{font-size:12px;color:var(--text-2);margin-top:10px;}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;}

/* Menu */
.menu{max-width:640px;}
.menu-head{margin-bottom:14px;}
.menu-head .t{font-size:19px;font-weight:700;letter-spacing:-.02em;color:var(--text);}
.menu-head .s{font-size:13px;color:var(--text-2);margin-top:3px;}
.menu-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;}
@media (max-width:560px){.menu-grid{grid-template-columns:1fr;}}
.menu-card{display:flex;align-items:flex-start;gap:12px;padding:14px;text-align:left;
  border:1px solid var(--border);border-radius:var(--radius);background:var(--surface);
  cursor:pointer;transition:border-color .15s,box-shadow .15s,transform .15s;
  font-family:var(--font);color:var(--text);}
.menu-card:hover{border-color:var(--accent-border);box-shadow:var(--shadow);transform:translateY(-1px);}
.menu-card:active{transform:translateY(0);box-shadow:var(--shadow-sm);}
.menu-card:focus-visible{outline:2px solid var(--accent);outline-offset:2px;}
.menu-card .ic{flex-shrink:0;width:36px;height:36px;border-radius:9px;display:grid;
  place-items:center;background:var(--accent-soft);color:var(--accent);}
.menu-card .ic svg{width:18px;height:18px;}
.menu-card .l{font-size:13.5px;font-weight:600;color:var(--text);line-height:1.3;}
.menu-card .d{font-size:12px;color:var(--text-2);margin-top:3px;line-height:1.45;}
"""


# ==============================================================
#  PART 7 — THE CAPTURE UI (our "frontend")
#  ----------------------------------------
#  The UI runs JavaScript inside a sandboxed web page, so the
#  camera needs special permission. To avoid showing nothing when
#  the camera is blocked we:
#    - show the buttons IMMEDIATELY
#    - only ask for the camera when "Start camera" is clicked
#    - always offer a "Choose a photo" option that needs no
#      camera permission at all
#
#  One function powers EVERY screen (recording, interpreter):
#  you give it a title + extra buttons, it shows the UI and
#  returns {"action": ..., "data": ...} where data is the photo
#  for action == "capture".
# ==============================================================
CAPTURE_JS = r"""
function captureUI() {
    return new Promise((resolve) => {
        // Build the UI (hint, buttons, video area, file picker, error box)
        const wrap = document.createElement('div');
        wrap.className = 'sl-ui';
        wrap.style.cssText = 'max-width:560px;';
        const hint = document.createElement('div');
        hint.textContent = __TITLE__;
        hint.className = 'hint';
        hint.style.cssText = 'margin-bottom:10px;';
        const row = document.createElement('div');
        row.className = 'row';
        const btnCam = document.createElement('button');
        btnCam.textContent = 'Start camera';
        btnCam.className = 'btn primary';
        const btnFile = document.createElement('button');
        btnFile.textContent = 'Choose a photo';
        btnFile.className = 'btn';
        const errBox = document.createElement('div');
        errBox.className = 'err';
        errBox.style.cssText = 'display:none;margin-top:8px;';
        const video = document.createElement('video');
        video.style.cssText = 'display:none;max-width:480px;width:100%;border-radius:8px;margin-top:10px;';
        video.playsInline = true;
        video.muted = true;
        const fileInput = document.createElement('input');
        fileInput.type = 'file';
        fileInput.accept = 'image/*';
        fileInput.style.display = 'none';

        // Extra buttons (skip / undo / clear / done) come from Python
        const extra = __BUTTONS__;
        const extraBtns = [];
        for (const b of extra) {
            const btn = document.createElement('button');
            btn.textContent = b.label;
            btn.className = 'btn';
            btn.onclick = () => {
                if (stream) { stream.getVideoTracks()[0].stop(); }
                wrap.remove();
                resolve({ action: b.action });
            };
            extraBtns.push(btn);
        }

        row.append(btnCam, btnFile, ...extraBtns);
        wrap.append(hint, row, video, fileInput, errBox);
        document.body.appendChild(wrap);
        try { google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true); } catch (e) {}

        let stream = null;  // becomes the camera feed once started
        btnCam.onclick = async () => {
            // If the camera is already running, capture a frame
            if (stream) {
                const canvas = document.createElement('canvas');
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
                canvas.getContext('2d').drawImage(video, 0, 0);
                stream.getVideoTracks()[0].stop();
                stream = null;
                wrap.remove();
                resolve({ action: 'capture', data: canvas.toDataURL('image/jpeg', 0.9) });
                return;
            }
            // Otherwise, try to start the camera
            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: true });
                video.srcObject = stream;
                video.style.display = 'block';
                await video.play();
                btnCam.textContent = 'Capture frame';
                errBox.style.display = 'none';
            } catch (err) {
                // Show a clear message instead of leaving the screen empty
                errBox.textContent = 'Camera unavailable (' + err.name + '). '
                    + "Use the 'Choose a photo' button below — it always works.";
                errBox.style.display = 'block';
            }
        };
        // The file picker needs no camera permission at all
        btnFile.onclick = () => fileInput.click();
        fileInput.onchange = () => {
            const file = fileInput.files[0];
            if (!file) return;
            const reader = new FileReader();
            reader.onload = () => { wrap.remove(); resolve({ action: 'capture', data: reader.result }); };
            reader.readAsDataURL(file);
        };
    });
}
"""


def capture_ui(title, buttons=()):
    """Show the capture UI and wait for the user. Returns a dict
    like {"action": "capture", "data": "data:image/jpeg;base64,..."}."""
    display(HTML(f"<style>{UI_DARK_CSS}</style>"))  # dark-mode friendly
    js = CAPTURE_JS.replace("__TITLE__", json.dumps(title))
    js = js.replace("__BUTTONS__", json.dumps(list(buttons)))
    display(Javascript(js))
    return eval_js_json("captureUI()")


def eval_js_json(expr):
    """Run JS and always get a dict back."""
    raw = eval_js(expr)
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return {"action": raw}
    return {"action": str(raw)}


def decode_data_url(data_url):
    """'data:image/jpeg;base64,....' -> raw image bytes."""
    return base64.b64decode(data_url.split(",", 1)[1])


# ==============================================================
#  PART 8 — RECORD YOUR OWN SIGNS
#  ------------------------------
#  For every sign in MY_SIGNS, take SAMPLES_PER_SIGN photos.
#  Each photo becomes one row: the sign name + 63 numbers.
#  Everything is saved to my_signs.csv.
# ==============================================================
UI_CSS = """
.slapp{font-family:var(--font);background:var(--surface);color:var(--text);
  border:1px solid var(--border);border-radius:var(--radius);padding:18px;
  max-width:640px;margin:10px 0;}
.slapp .t{font-size:12px;color:var(--text-2);margin-top:6px;}
.slapp .big{font-size:15px;font-weight:700;color:var(--text);}
.slapp img.thumb{max-width:420px;width:100%;border-radius:var(--radius-sm);
  border:1px solid var(--border);margin:8px 0;}
.slapp .sent{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0;}
.slapp .ch{background:var(--surface-2);border:1px solid var(--border-strong);
  border-radius:var(--radius-sm);padding:4px 12px;font-size:20px;font-weight:700;
  letter-spacing:2px;color:var(--text);}
.slapp .ch.new{background:var(--accent-soft);border-color:var(--accent-border);color:var(--accent);}
.slapp .pill{display:inline-block;background:var(--surface-2);border:1px solid var(--border-strong);
  border-radius:var(--radius-sm);padding:3px 10px;font-size:13px;font-weight:600;color:var(--text);}
.slapp .mono{font-family:var(--mono);}
.slapp .ta{width:100%;background:var(--surface);color:var(--text);
  border:1px solid var(--border-strong);border-radius:var(--radius-sm);
  font-family:var(--mono);font-size:13px;padding:8px;margin:8px 0;
  resize:vertical;box-sizing:border-box;}
.slapp .cp{background:var(--accent);color:#fff;border:none;
  border-radius:var(--radius-sm);padding:8px 16px;font-size:13px;font-weight:600;
  cursor:pointer;margin-top:10px;font-family:var(--font);}
.slapp .cp:hover{background:var(--accent-hover);}

/* Live interpreter — app-style panel */
.liv{font-family:var(--font);background:var(--surface);border:1px solid var(--border);
  border-radius:var(--radius);max-width:760px;margin:10px 0;overflow:hidden;
  box-shadow:var(--shadow);}
.liv .liv-head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;
  padding:14px 18px;background:var(--surface-2);border-bottom:1px solid var(--border);}
.liv .t1{font-size:16px;font-weight:800;color:var(--text);letter-spacing:-.02em;}
.liv .t2{font-size:12px;color:var(--text-2);margin-top:2px;}
.liv .liv-badge{flex-shrink:0;font-size:11px;font-weight:700;padding:4px 10px;
  border-radius:999px;background:var(--accent-soft);color:var(--accent);
  border:1px solid var(--accent-border);white-space:nowrap;}
.liv .liv-body{display:flex;gap:16px;padding:16px 18px;flex-wrap:wrap;}
.liv .liv-video{flex:1 1 240px;min-width:240px;}
.liv .liv-video video{width:100%;border-radius:var(--radius-sm);background:#000;display:none;
  aspect-ratio:4/3;object-fit:cover;}
.liv .cam-hint{font-size:11px;color:var(--text-3);margin-top:6px;text-align:center;}
.liv .liv-panel{flex:1 1 240px;min-width:240px;}
.liv .liv-bar{display:flex;gap:8px;flex-wrap:wrap;padding:12px 18px;
  border-top:1px solid var(--border);background:var(--surface-2);}
.liv .liv-btn{font-size:13px;font-weight:600;padding:8px 14px;border-radius:var(--radius-sm);
  cursor:pointer;border:1px solid var(--border-strong);background:var(--surface);
  color:var(--text);font-family:var(--font);transition:background .12s,border-color .12s;}
.liv .liv-btn:hover{background:var(--surface-2);border-color:var(--text-3);}
.liv .liv-btn.primary{background:var(--accent);border-color:var(--accent);color:#fff;}
.liv .liv-btn.primary:hover{background:var(--accent-hover);border-color:var(--accent-hover);}
.liv .liv-btn:disabled{opacity:.55;cursor:default;}
.liv .k{font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--text-3);}
.liv .row{display:flex;align-items:baseline;justify-content:space-between;gap:8px;}
.liv .preview{font-family:var(--mono);font-size:13px;color:var(--text-2);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.liv .sent{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0;min-height:38px;align-items:center;}
.liv .ch{background:var(--surface-2);border:1px solid var(--border-strong);
  border-radius:var(--radius-sm);padding:4px 12px;font-size:22px;font-weight:700;
  color:var(--text);line-height:1.1;}
.liv .ch.sp{background:var(--surface-2);color:var(--text-3);font-size:13px;padding:7px 9px;}
.liv .ch.new{background:var(--accent-soft);border-color:var(--accent-border);color:var(--accent);}
.liv .empty{font-size:13px;color:var(--text-3);}
.liv .cur{display:flex;align-items:center;gap:8px;}
.liv .cur.none{font-size:13px;color:var(--text-3);}
.liv .cur-sign{font-size:26px;font-weight:800;color:var(--text);line-height:1;}
.liv .cur-conf{font-size:11px;font-weight:700;color:var(--accent);background:var(--accent-soft);
  border-radius:999px;padding:2px 8px;}
.liv .steady{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--text-2);margin-top:6px;}
.liv .meter{flex:1;height:5px;border-radius:999px;background:var(--border);overflow:hidden;}
.liv .meter > i{display:block;height:100%;background:var(--accent);border-radius:999px;
  transition:width .15s ease;}
.liv .commit{font-size:12px;font-weight:700;color:var(--accent);margin-top:8px;}
.liv .commit.del{color:var(--danger);}
.liv .note{font-size:12px;color:var(--danger);margin-top:8px;}
.liv .ta{width:100%;background:var(--surface);color:var(--text);
  border:1px solid var(--border-strong);border-radius:var(--radius-sm);
  font-family:var(--mono);font-size:14px;padding:8px;margin:8px 0;
  resize:vertical;box-sizing:border-box;}
.liv .cp{background:var(--accent);color:#fff;border:none;border-radius:var(--radius-sm);
  padding:8px 16px;font-size:13px;font-weight:600;cursor:pointer;font-family:var(--font);}
.liv .cp:hover{background:var(--accent-hover);}
"""

NO_HAND_HTML = """
<style>{css}</style>
<div class="slapp" style="border-color:var(--danger)">
  <div class="big" style="color:var(--danger)">No hand detected</div>
  <div class="t">Make sure your hand is clearly in frame, with good lighting,
  palm facing the camera. Then try again.</div>
</div>""".format(css=UI_CSS)


def sample_saved_card(sign, index, result):
    """Small card shown after every recorded sample (photo + skeleton)."""
    skeleton = draw_skeleton(result["image_bgr"], result["raw"])
    ok, encoded = cv2.imencode(".png", skeleton)
    photo_b64 = base64.b64encode(encoded.tobytes()).decode()
    return f"""
<style>{UI_CSS}</style>
<div class="slapp">
  <div class="big">Sign "{sign}" — sample {index}/{SAMPLES_PER_SIGN} ✓</div>
  <img class="thumb" src="data:image/png;base64,{photo_b64}">
  <div class="t">{result['handedness']} hand · {result['confidence']:.0%} confident · {result['latency_ms']:.0f} ms</div>
</div>"""


def record_signs():
    """Record SAMPLES_PER_SIGN photos for every sign in MY_SIGNS."""
    rows = []
    for sign in MY_SIGNS:
        clear_output(wait=True)
        display(HTML(f"""
<style>{UI_CSS}</style>
<div class="slapp">
  <div class="big">Recording "{sign}" — {SAMPLES_PER_SIGN} samples</div>
  <div class="t">Hold the sign still and capture {SAMPLES_PER_SIGN} times.
  Move your hand a little between shots (angle, distance) — that variety is
  what makes the model actually work.</div>
</div>"""))
        saved = 0
        while saved < SAMPLES_PER_SIGN:
            response = capture_ui(
                title=f'"{sign}" — sample {saved + 1}/{SAMPLES_PER_SIGN}. '
                      f"Hold the sign, then click Capture.",
                buttons=[("skip", "Skip this sign")],
            )
            if response.get("action") == "skip":
                break
            result = detect_hand(decode_data_url(response.get("data", "")))
            clear_output(wait=True)  # remove the capture buttons
            if result is None:
                display(HTML(NO_HAND_HTML))  # try again, don't count it
                continue
            rows.append([sign] + [round(float(v), 6) for v in result["features"]])
            saved += 1
            display(HTML(sample_saved_card(sign, saved, result)))

    if not rows:
        print("Nothing recorded — no file written.")
        return

    # Save every sample as one CSV row: label, f0, f1, ..., f62
    with open(MY_SIGNS_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label"] + [f"f{i}" for i in range(63)])
        writer.writerows(rows)

    counts = {}
    for row in rows:
        counts[row[0]] = counts.get(row[0], 0) + 1
    print(f"Saved {len(rows)} samples → {MY_SIGNS_FILE}  {counts}")
    print("Next: train on them from the menu ('Train on my signs').")


# ==============================================================
#  PART 9 — LOADING DATASETS
#  -------------------------
#  Both our recordings and the Kaggle A-Z dataset are CSVs with
#  one label column + 63 number columns. We don't assume the
#  Kaggle file's exact column names — we FIND the label column.
# ==============================================================
def read_sign_csv(path):
    """Read any sign CSV -> (features (n, 63), labels (n,))."""
    df = pd.read_csv(path)

    # Drop auto index columns like "Unnamed: 0"
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]

    # 1. Find the label column by its name
    label_col = None
    for candidate in ["label", "class", "target", "letter", "sign",
                      "Label", "Class", "Target", "Letter", "Sign"]:
        if candidate in df.columns:
            label_col = candidate
            break

    # 2. Otherwise: the first column that isn't numbers
    if label_col is None:
        non_numeric = [c for c in df.columns
                       if not pd.api.types.is_numeric_dtype(df[c])]
        if non_numeric:
            label_col = non_numeric[0]

    if label_col is None:
        print(f"{path}: couldn't find a label column.")
        return np.empty((0, 63)), np.empty((0,), dtype=object)

    feature_cols = [c for c in df.columns if c != label_col]
    features = df[feature_cols].to_numpy(dtype=float)
    labels = df[label_col].astype(str).str.strip().to_numpy()

    # 3. Sanity checks
    if features.shape[1] != 63:
        print(f"{path}: {features.shape[1]} feature columns — expected 63 "
              f"(21 landmarks × 3).")
        return np.empty((0, 63)), np.empty((0,), dtype=object)

    # Drop broken rows: NaN, or all zeros (MediaPipe found no hand)
    good = np.isfinite(features).all(axis=1) & (np.abs(features).sum(axis=1) > 1e-9)
    dropped = int((~good).sum())
    if dropped:
        print(f"{path}: dropped {dropped} broken rows (NaN / no hand).")
    features, labels = features[good], labels[good]

    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    print(f"{path}: {len(features)} rows, {len(counts)} signs → {counts}")
    return features, labels


def train_my_signs():
    """Train the MLP on your own recordings (my_signs.csv)."""
    if not os.path.exists(MY_SIGNS_FILE):
        print("No my_signs.csv yet — record some signs first "
              "(menu → Record my signs).")
        return
    features, labels = read_sign_csv(MY_SIGNS_FILE)
    train_mlp(features, labels, "your recordings")


def train_my_folder():
    """Train on your own folder of photos: one subfolder per sign.

    Layout:   my_data/A/img1.jpg, my_data/A/img2.jpg,
              my_data/1/img1.jpg,  my_data/hello/img1.jpg ...
    The subfolder's name becomes the sign's name (A, 1, hello, ...).

    Your folder can be:
      - on YOUR computer  -> type its full path
      - somewhere else    -> press Enter, then upload a ZIP of it
    """
    print("Each subfolder of your data folder is one sign "
          "(A/, 1/, hello/, ...).")
    folder = input("Type the folder's path on your computer — or just "
                   "press Enter to upload a ZIP: "
                   ).strip()

    if not folder:
        # No path typed -> ask the browser for a ZIP of the folder
        print("Upload a ZIP of your folder (right-click the folder on your "
              "computer → 'Compress' / 'Send to > Compressed folder', then "
              "choose the .zip here).")
        uploaded = files.upload()
        if not uploaded:
            print("No file uploaded — nothing to do.")
            return
        zip_name, zip_bytes = next(iter(uploaded.items()))
        if not zip_name.lower().endswith(".zip"):
            print(f"'{zip_name}' isn't a ZIP — please upload the .zip file.")
            return
        folder = "folder_data"
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            archive.extractall(folder)
        print(f"Extracted '{zip_name}' → {folder}/")

    if not os.path.isdir(folder):
        print(f"'{folder}' isn't a folder in this session.")
        print("Make sure the path is right — or press Enter next time to "
              "upload a ZIP instead.")
        return

    image_files = find_image_files(folder)
    if not image_files:
        print(f"No images (.jpg/.png/...) found inside {folder}.")
        print("Check the path and try again.")
        return

    rows = convert_images_to_csv(image_files, folder_labels=True)
    if not rows:
        print("No hands were detected in the photos — try photos with a "
              "clear hand, good lighting, palm facing the camera.")
        return
    save_rows_to_csv(rows, "my_folder.csv")
    features, labels = read_sign_csv("my_folder.csv")
    train_mlp(features, labels, f'your folder "{folder}"')


def find_table_files(folder):
    """Find CSV-like files (some datasets use .data or .txt instead)."""
    found = []
    for root, dirs, files in os.walk(folder):
        for name in files:
            if name.lower().endswith((".csv", ".data", ".txt", ".tsv")):
                found.append(os.path.join(root, name))
    return sorted(found)


def find_image_files(folder):
    """Find every image file in the folder."""
    found = []
    for root, dirs, files in os.walk(folder):
        for name in files:
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                found.append(os.path.join(root, name))
    return sorted(found)


def label_from_path(path):
    """Guess the sign from the folder/file name (A, B, ..., Z).

    Different datasets name their folders differently:
      - dataset/A/63.jpg          -> "A" (single-letter folder)
      - dataset/M-samples/63.jpg  -> "M" (letter + suffix)
      - A_123.jpg                 -> "A" (letter in the file name)
    """
    parent = os.path.basename(os.path.dirname(path))
    if len(parent) == 1 and parent.isalnum():  # "A" or "1"
        return parent.upper()
    # strip a suffix like "-samples" / "_samples" from the folder name
    for sep in ["-", "_", " "]:
        head = parent.split(sep)[0]
        if len(head) == 1 and head.isalnum():
            return head.upper()
    name = os.path.basename(path)
    for ch in name:
        if ch.isalnum():
            return ch.upper()
    return "?"


def convert_images_to_csv(image_files, folder_labels=False):
    """Run MediaPipe on every image -> rows of (label + 63 numbers).

    With folder_labels=True, the immediate parent folder's name IS the
    sign (my_data/A/x.jpg -> "A", my_data/1/x.jpg -> "1"). Otherwise
    the label is guessed from the folder/file name as before."""
    rows = []
    skipped = 0
    total = len(image_files)
    print(f"Found {total} images — running MediaPipe on each one (one-time, "
          f"takes a few minutes for a big dataset)...")
    for i, path in enumerate(image_files):
        if folder_labels:
            label = os.path.basename(os.path.dirname(path)).strip() or "?"
        else:
            label = label_from_path(path)
        with open(path, "rb") as f:
            result = detect_hand(f.read())
        if result is None:
            skipped += 1
        else:
            rows.append([label] + [round(float(v), 6) for v in result["features"]])
        if (i + 1) % 200 == 0 or i + 1 == total:
            print(f"  {i + 1}/{total} done · {len(rows)} hands found · {skipped} skipped")
    print(f"Converted {len(rows)} images into landmark rows "
          f"({skipped} images had no detectable hand and were skipped).")
    return rows


def save_rows_to_csv(rows, path="asl_kaggle.csv"):
    """Save rows (each [label, f0..f62]) as a CSV with a header."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label"] + [f"f{i}" for i in range(63)])
        writer.writerows(rows)
    print(f"Saved → {path}")


def print_folder_sample(folder, limit=20):
    """Show what's inside the dataset folder (for debugging)."""
    shown = []
    for root, dirs, files in os.walk(folder):
        for name in files[:8]:
            shown.append(os.path.relpath(os.path.join(root, name), folder))
        if len(shown) >= limit:
            break
    print("What's inside the dataset folder (first few files):")
    for rel in shown[:limit]:
        print("  ", rel)


def train_kaggle_asl():
    """Download the Kaggle A-Z dataset and train the MLP on it.

    The archive can be landmark tables (CSV / .data / .txt) or raw
    images. Tables are read directly; images are converted to the
    63-number rows by running our own MediaPipe detection on them.
    """
    features = labels = None
    source_name = "Kaggle A-Z dataset"
    try:
        print("Downloading the Kaggle A-Z dataset (only once per session) ...")
        folder = kagglehub.dataset_download(KAGGLE_DATASET)

        # Case 1 — the dataset already contains landmark tables
        table_files = find_table_files(folder)
        if table_files:
            all_features, all_labels = [], []
            for path in table_files:
                feats, labs = read_sign_csv(path)
                if len(feats):
                    all_features.append(feats)
                    all_labels.append(labs)
            if all_features:
                features = np.vstack(all_features)
                labels = np.concatenate(all_labels)
                rows = [[label] + [round(float(v), 6) for v in feat]
                        for label, feat in zip(labels, features)]
                save_rows_to_csv(rows)  # keep a copy in the notebook

        # Case 2 — raw images: convert them with our own MediaPipe
        if features is None:
            image_files = find_image_files(folder)
            if image_files:
                rows = convert_images_to_csv(image_files)
                if not rows:
                    print("No hands were detected in the images — they may be "
                          "too small or already processed. Try 'Record my ' "
                          "signs instead.")
                    return
                save_rows_to_csv(rows)
                features, labels = read_sign_csv("asl_kaggle.csv")
                source_name = "Kaggle A-Z (converted from images)"

        # Case 3 — something else: show what's actually in the archive
        if features is None:
            print("No CSV files and no images found in the dataset folder.")
            print_folder_sample(folder)
            print("If the dataset has another format, tell me what's inside "
                  "and I'll add support.")
            return
    except Exception as error:
        print("Couldn't download/read the Kaggle dataset:", error)
        print("Check your internet connection — or record your own signs "
              "instead.")
        return

    # Training happens OUTSIDE the try — its own messages stay clear
    train_mlp(features, labels, source_name)


# ==============================================================
#  PART 10 — TRAIN THE MULTILAYER PERCEPTRON
#  -----------------------------------------
#  Inputs:  the 63 normalized numbers.
#  Layers:  63 → (your HIDDEN_LAYERS at the top of this file) →
#           one output per sign.
#  A perceptron is just a "weighted vote" per neuron, and an MLP
#  stacks several layers of them so it can learn tricky shapes.
#  Tune HIDDEN_LAYERS / MAX_ITER / LEARNING_RATE at the top of
#  this file and re-run the menu option to retrain.
# ==============================================================
trained_model = None      # the fitted MLP
trained_scaler = None     # standardizes the 63 numbers (mean 0, std 1)
trained_classes = []      # the sign names, in the model's order


# ==============================================================
#  PYTORCH TRAINING HELPERS
#  -----------------------
#  The MLP itself is now a PyTorch network (63 inputs -> your hidden
#  layers -> one output per sign). Everything around it — the 63-number
#  MediaPipe pipeline, the scaler, the train/test split, the analysis —
#  stays exactly the same as before.
# ==============================================================
def build_torch_mlp(hidden_layers, n_output):
    """63 inputs -> the hidden layers you chose -> one output per sign."""
    layers, in_features = [], 63
    for h in hidden_layers:
        layers.append(nn.Linear(in_features, h))
        layers.append(nn.ReLU())
        in_features = h
    layers.append(nn.Linear(in_features, n_output))
    return nn.Sequential(*layers)


def torch_proba(model, X_standardized):
    """Softmax probabilities for an already-standardized (n, 63) array."""
    x = torch.tensor(np.asarray(X_standardized, dtype=float),
                     dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    return torch.softmax(logits, dim=1).numpy()


def model_proba_one(model, vector_standardized):
    """Probabilities for one standardized row — PyTorch model, or a
    legacy sklearn model (so old asl_model.pkl files still work)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(vector_standardized)
    return torch_proba(model, vector_standardized)


def model_predict(model, X_standardized):
    """Predicted class numbers for an already-standardized array."""
    if hasattr(model, "predict"):
        return model.predict(X_standardized)
    return np.argmax(torch_proba(model, X_standardized), axis=1)


def fit_torch_mlp(X_train, y_train, n_classes, early_stop):
    """Train the MLP in PyTorch with Adam (same learning rate knob as
    before). Returns (model, epochs_used).

    With early_stop on, 10% of the training rows are held aside as a
    validation set and training stops when validation loss hasn't
    improved for 10 epochs — the same idea as sklearn's early stopping.
    """
    torch.manual_seed(42)  # reproducible, like the old random_state=42

    if early_stop:
        try:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.1, stratify=y_train,
                random_state=42)
        except ValueError:
            early_stop = False  # a sign is too small for a fair validation slice
    if not early_stop:
        X_val = y_val = None
        print("(early stopping off — training for the full run)")

    model = build_torch_mlp(list(HIDDEN_LAYERS), n_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.long)

    best_state, best_loss, wait, epochs_used = None, float("inf"), 0, MAX_ITER

    for epoch in range(1, MAX_ITER + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(Xt), yt)
        loss.backward()
        optimizer.step()

        if early_stop:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(
                    model(torch.tensor(X_val, dtype=torch.float32)),
                    torch.tensor(y_val, dtype=torch.long)).item()
            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = {k: v.clone()
                              for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= 10:
                    epochs_used = epoch
                    break

        if epoch % 50 == 0 or epoch == MAX_ITER:
            print(f"  epoch {epoch}/{MAX_ITER}  loss {loss.item():.4f}"
                  + (f"  val loss {val_loss:.4f}" if early_stop else ""))

    if best_state is not None:
        model.load_state_dict(best_state)  # keep the best validation weights
    model.eval()
    return model, epochs_used


def train_mlp(features, labels, source_name):
    """Fit the MLP, show results, and save the model to disk."""
    global trained_model, trained_scaler, trained_classes

    features = np.asarray(features, dtype=float)
    labels = np.asarray([str(label) for label in labels])

    if len(features) == 0:
        print("No training data — nothing to train on.")
        return
    if features.shape[1] != 63:
        print(f"Expected 63 features per row, got {features.shape[1]}.")
        return

    sign_names = sorted(set(labels))
    if len(sign_names) < 2:
        print(f"Only one sign so far ({sign_names}) — record at least 2 "
              f"different signs before training.")
        return

    # Make sure the architecture settings at the top of this file are sane
    if not HIDDEN_LAYERS or any(int(h) < 1 for h in HIDDEN_LAYERS):
        print("HIDDEN_LAYERS must be a list of positive integers, "
              "e.g. [128, 64]. Fix it at the top of this file and re-run.")
        return

    # The MLP only speaks numbers, so give every sign its own number.
    # The order is the same as sign_names, so later we can translate
    # a predicted number back into the sign's name.
    sign_to_number = {name: i for i, name in enumerate(sign_names)}
    labels = np.array([sign_to_number[label] for label in labels])

    print(f"{source_name}: {len(features)} samples, "
          f"{len(sign_names)} signs → {sign_names}")

    if MIRROR_AUGMENT:
        # Flipping a hand left↔right = negating its x values, which live
        # at indexes 0, 3, 6, ... of the feature vector. Adding the flipped
        # copy teaches the model BOTH hands, so it works no matter which
        # hand you sign with.
        flipped = features.copy()
        flipped[:, 0::3] *= -1
        features = np.vstack([features, flipped])
        labels = np.concatenate([labels, labels])
        print(f"🪞 Mirror augmentation on: {len(features)} samples now "
              f"(originals + mirrored).")

    # Signs with < 5 samples would make the test split unreliable
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    tiny = [name for name, n in counts.items() if n < 5]
    if tiny:
        tiny_names = [sign_names[name] for name in tiny]
        print(f"Dropping signs with < 5 samples: {tiny_names}")
        keep = np.array([label not in tiny for label in labels])
        features, labels = features[keep], labels[keep]

    # The drop can leave too few signs — recheck before training
    remaining = sorted(set(labels))
    if len(remaining) < 2:
        print("Only one sign is left after dropping tiny classes — record "
              "at least 5 samples per sign and try again.")
        return
    # Rebuild the name list so it matches the signs that survived — and
    # RENUMBER the labels 0..n-1 again. The drop left holes in the old
    # numbers (e.g. 0..28 minus one sign), so a surviving label like 28
    # would be bigger than the model's n_classes and crash with
    # "Target 28 is out of bounds".
    sign_names = [sign_names[i] for i in remaining]
    renumber = {old: new for new, old in enumerate(remaining)}
    labels = np.array([renumber[label] for label in labels])

    # Split into train/test — but only if there are enough samples to make
    # a fair test set. With a tiny dataset we'd rather train on everything
    # than hold out so little that the numbers are meaningless.
    use_holdout = len(features) >= 30
    if use_holdout:
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                features, labels, test_size=0.2, stratify=labels,
                random_state=42)
        except ValueError:
            use_holdout = False  # not enough samples per sign for a fair split
    if not use_holdout:
        X_train = X_test = features
        y_train = y_test = labels
        print("Small dataset — training on everything. The accuracy below is on "
              "the training data itself, so it's optimistic. Record more samples "
              "per sign for a real test.")

    # Standardize: every feature gets mean 0, standard deviation 1.
    # The MLP learns much better from numbers in the same range.
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    arch = " → ".join(str(h) for h in HIDDEN_LAYERS)
    print(f"Training the MLP ({features.shape[1]} → {arch} → "
          f"{len(sign_names)} signs) in PyTorch...")
    model, epochs_used = fit_torch_mlp(
        X_train, y_train, n_classes=len(sign_names),
        early_stop=(use_holdout and len(features) >= 100))
    if epochs_used < MAX_ITER:
        print(f"(early stopping — stopped after {epochs_used}/{MAX_ITER} epochs)")

    predictions = model_predict(model, X_test)
    accuracy = accuracy_score(y_test, predictions)
    label = "Test accuracy" if use_holdout else "Training accuracy (optimistic)"
    print(f"\n{label}: {accuracy:.1%}  ({len(X_test)} samples)")

    # Save so the interpreter can reload it later (or in another run)
    trained_model, trained_scaler, trained_classes = model, scaler, sign_names
    joblib.dump({"model": model, "scaler": scaler, "classes": sign_names},
                MODEL_FILE)
    print(f"Saved → {MODEL_FILE} (reloads with load_saved_model())")

    # Also save a copy to your computer, so the trained weights live on
    # after this run
    if AUTO_DOWNLOAD_MODEL:
        try:
            files.download(MODEL_FILE)
            print("Also sent a copy to your computer (check your "
                  "Downloads folder).")
        except Exception:
            print("   (the auto-download didn't start — use the "
                  "Download my model menu option, or the files panel)")
        export_torch_model()          # .pt copy + download, for run_asl_model.py
    else:
        export_torch_model(download=False)  # keep a .pt next to the .pkl anyway

    print("\n" + "=" * 42)
    print("PER-CLASS REPORT (precision / recall per sign)")
    print("=" * 42)
    print(classification_report(y_test, predictions,
                                target_names=sign_names, zero_division=0))

    print_confusion_text(y_test, predictions, sign_names)
    plot_confusion(model, X_test, y_test, sign_names)
    print_most_confused(model, X_test, y_test, sign_names)
    stability_experiment(X_test, y_test, sign_names)


def classify_one(features):
    """Turn one 63-number vector into (predicted sign, confidence)."""
    if trained_model is None:
        raise RuntimeError("No trained model yet — train from the menu first.")
    vector = trained_scaler.transform(
        np.asarray(features, dtype=float).reshape(1, -1))
    probabilities = model_proba_one(trained_model, vector)[0]
    best = int(np.argmax(probabilities))
    return trained_classes[best], float(probabilities[best])


def load_saved_model():
    """Reload the trained model from disk (survives re-running cells)."""
    global trained_model, trained_scaler, trained_classes
    if not os.path.exists(MODEL_FILE):
        print(f"{MODEL_FILE} not found — train a model first from the menu.")
        return None
    bundle = joblib.load(MODEL_FILE)
    trained_model = bundle["model"]
    trained_scaler = bundle["scaler"]
    trained_classes = bundle["classes"]
    print(f"📂 Loaded {MODEL_FILE}: {len(trained_classes)} signs → "
          f"{trained_classes}")
    return trained_model


# ==============================================================
#  PART 11 — ANALYZE THE RESULTS
# ==============================================================
def print_confusion_text(y_true, y_pred, sign_names):
    """A plain-text confusion matrix — readable anywhere, even if
    matplotlib can't draw the heatmap. Rows = true sign,
    columns = predicted sign, the diagonal = correct guesses."""
    n = len(sign_names)
    counts = np.zeros((n, n), dtype=int)
    for true, predicted in zip(y_true, y_pred):
        counts[true, predicted] += 1

    width = max(len(name) for name in sign_names) + 1
    header = " " * (width + 2) + "".join(f"{name:>{width}}" for name in sign_names)
    print("\nCONFUSION MATRIX (rows = true sign, columns = predicted):")
    print(header)
    for i, name in enumerate(sign_names):
        row = "".join(f"{counts[i, j]:>{width}}" for j in range(n))
        print(f"{name:>{width + 2}} {row}")
    correct = sum(counts[i, i] for i in range(n))
    total = counts.sum()
    print(f"(diagonal = correct → {correct}/{total})")


def plot_confusion(model, X_test, y_test, sign_names):
    """A heatmap of true sign vs predicted sign (test set)."""
    try:
        display_obj = ConfusionMatrixDisplay.from_predictions(
            y_test, model_predict(model, X_test), cmap="Blues",
            colorbar=False, display_labels=sign_names)
        display_obj.ax_.set_title("Confusion matrix (test set)")
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.show()
    except Exception as error:
        print("Couldn't draw the confusion matrix:", error)


def print_most_confused(model, X_test, y_test, sign_names):
    """Which signs does the model mix up the most?"""
    predictions = model_predict(model, X_test)
    pairs = {}
    for true, predicted in zip(y_test, predictions):
        if true != predicted:
            pairs[(sign_names[true], sign_names[predicted])] = \
                pairs.get((sign_names[true], sign_names[predicted]), 0) + 1
    if not pairs:
        print("\nNo confusions on the test set — the model got everything right!")
        return
    print("\nMOST CONFUSED PAIRS (true → predicted):")
    for (true, predicted), count in sorted(pairs.items(),
                                           key=lambda kv: -kv[1])[:6]:
        print(f"  {true} → {predicted}   ({count}x)")


def stability_experiment(X_test, y_test, sign_names, thresholds=(1, 2, 3, 4, 5),
                         max_samples=120, noise=0.05):
    """Simulate holding each test sign still (with a little jitter) and
    watch what the stability rule commits for different thresholds.
    Shows the tradeoff: low threshold = fast but twitchy, high = steady
    but slower."""
    rng = np.random.RandomState(7)
    n = min(max_samples, len(X_test))
    indexes = rng.choice(len(X_test), n, replace=False)

    print("\n" + "=" * 42)
    print("STABILITY EXPERIMENT (simulated shaky holds on the test set)")
    print("=" * 42)
    print(f"{'threshold':>9} | {'correct commits':>14} | {'avg frames':>10}")
    for threshold in thresholds:
        correct = 0
        frames_used = []
        for i in indexes:
            # a "hold": the real features + tiny random wobble each frame
            sequence = X_test[i] + rng.normal(0, noise, (threshold + 3, 63))
            predictions = [classify_one(row)[0] for row in sequence]

            # apply the same rule the live interpreter uses
            stable, count, committed, frames = None, 0, None, 0
            for prediction in predictions:
                frames += 1
                if prediction == stable:
                    count += 1
                else:
                    stable, count = prediction, 1
                if count >= threshold:
                    committed = stable
                    break
            if committed == sign_names[y_test[i]]:
                correct += 1
                frames_used.append(frames)
        average = (sum(frames_used) / len(frames_used)) if frames_used else 0
        print(f"{threshold:>9} | {correct / n:>13.0%} | {average:>9.1f}")
    print("Interpretation: threshold = 1 commits on the very first frame "
          "(jittery).")
    print("Higher thresholds wait for several agreeing frames — steadier, "
          "but a bit slower.")


# ==============================================================
#  PART 12 — THE LIVE INTERPRETER
#  ------------------------------
#  Hold a sign, click Capture. The model predicts a letter. The
#  letter is only ADDED to the sentence once the SAME prediction
#  comes back STABILITY times in a row — that's the "held steady"
#  rule. Watch the caption build up word by word.
# ==============================================================
def _display_sign(prediction):
    """Friendlier name for the special signs the model can output."""
    kind = (prediction or "").strip().upper()
    return {"SPACE": "space", "NOTHING": "resting",
            "DEL": "delete", "DELETE": "delete"}.get(kind, prediction)


def sign_token(prediction):
    """What a committed prediction means in the sentence:
      - SPACE          -> add a real space " "
      - DEL / DELETE   -> backspace (remove the last sign)
      - NOTHING        -> ignore (neutral / resting sign)
      - anything else  -> the letter itself"""
    kind = (prediction or "").strip().upper()
    if kind == "SPACE":
        return " ", "add"
    if kind in ("DEL", "DELETE"):
        return None, "backspace"
    if kind == "NOTHING":
        return None, "ignore"
    return prediction, "add"


def sentence_text(sentence):
    """The committed signs as real text — spaces are actual spaces."""
    return "".join(sentence)


def chip_html(token, new=False):
    """One sentence token as a chip. A real space renders as a visible
    '␣' so you can see where the gaps are."""
    glyph = "␣" if token == " " else token
    cls = "ch sp" if token == " " else "ch"
    if new:
        cls += " new"
    return f'<span class="{cls}">{glyph}</span>'


def live_status_html(sentence, prediction, confidence,
                     stable_count, threshold, commit, frames, note=None):
    """The LIVE interpreter's sentence panel — refreshed every frame.

    `commit` is a human label for what just happened: None, the letter,
    "space", or "backspace"."""
    just_added = commit not in (None, "backspace")
    chips = "".join(
        chip_html(ch, new=(just_added and i == len(sentence) - 1))
        for i, ch in enumerate(sentence)
    )
    preview = sentence_text(sentence)
    pct = min(100, int(stable_count / threshold * 100)) if threshold else 0
    if prediction is None:
        seeing = '<div class="cur none">waiting for a sign…</div>'
    else:
        seeing = (
            f'<div class="cur"><span class="cur-sign">{_display_sign(prediction)}</span>'
            f'<span class="cur-conf">{confidence:.0%}</span></div>'
            f'<div class="steady"><span>steady {stable_count}/{threshold}</span>'
            f'<div class="meter"><i style="width:{pct}%"></i></div></div>'
        )
    if commit is None:
        commit_line = ""
    elif commit == "backspace":
        commit_line = '<div class="commit del">⌫ removed the last sign</div>'
    elif commit == "space":
        commit_line = '<div class="commit">✓ added a space</div>'
    else:
        commit_line = f'<div class="commit">✓ added <b>{commit}</b></div>'
    note_line = f'<div class="note">{note}</div>' if note else ""
    empty = '<div class="empty">Hold a sign steady to add a letter.</div>'
    return f"""<div class="liv-status">
  <div class="row"><span class="k">Sentence · {frames} frames</span>
    <span class="preview">{preview or "—"}</span></div>
  <div class="sent">{chips or empty}</div>
  {seeing}
  {commit_line}
  {note_line}
</div>"""


def _live_transport():
    """Which channel streams frames to Python?
      - 'colab': google.colab.kernel.invokeFunction -> register_callback
      - 'local': fetch('/api/frame') -> the run_trainer_locally.py bridge"""
    try:
        from google.colab import output as colab_output
        if hasattr(colab_output, "register_callback"):
            return "colab"
    except Exception:
        pass
    return "local"


#  One function powers the LIVE interpreter. Frames stream from the webcam
#  automatically (~4 per second) — no clicking. Each frame is sent to
#  Python, classified, and the status card updates in place. __TRANSPORT__
#  is swapped for "local" or "colab" when it runs.
LIVE_JS = r"""
function liveInterpreter() {
    return new Promise((resolve) => {
        const TRANSPORT = __TRANSPORT__;
        const wrap = document.createElement('div');
        wrap.className = 'liv';

        // Header bar: title + live status badge
        const head = document.createElement('div');
        head.className = 'liv-head';
        const ht = document.createElement('div');
        ht.innerHTML = '<div class="t1">Live interpreter</div>'
            + '<div class="t2">Hold a sign steady to add it · lower your hand to repeat a letter</div>';
        const badge = document.createElement('div');
        badge.className = 'liv-badge';
        badge.textContent = 'not started';
        head.append(ht, badge);

        // Body: camera feed on the left, sentence panel on the right
        const body = document.createElement('div');
        body.className = 'liv-body';

        const videoCol = document.createElement('div');
        videoCol.className = 'liv-video';
        const video = document.createElement('video');
        video.playsInline = true;
        video.muted = true;
        const camHint = document.createElement('div');
        camHint.className = 'cam-hint';
        camHint.textContent = 'Your camera feed appears here.';
        videoCol.append(video, camHint);

        const panelCol = document.createElement('div');
        panelCol.className = 'liv-panel';
        const status = document.createElement('div');
        status.innerHTML = '<div class="empty">Start the camera, then hold a sign steady.</div>';
        panelCol.append(status);

        body.append(videoCol, panelCol);

        // Control bar
        const bar = document.createElement('div');
        bar.className = 'liv-bar';
        const mk = (text, cls) => {
            const b = document.createElement('button');
            b.textContent = text;
            b.className = 'liv-btn ' + (cls || '');
            return b;
        };
        const btnStart = mk('Start camera', 'primary');
        const btnUndo = mk('Undo last');
        const btnClear = mk('Clear all');
        const btnDone = mk('Finish signing');
        bar.append(btnStart, btnUndo, btnClear, btnDone);

        wrap.append(head, body, bar);
        document.body.appendChild(wrap);
        try { google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true); } catch (e) {}

        let stream = null;
        let timer = null;
        let closed = false;

        const send = (payload) => {
            if (TRANSPORT === 'local') {
                return fetch('/api/frame', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ payload: payload }),
                }).then(r => r.json()).then(j => {
                    if (j.html && !closed) status.innerHTML = j.html;
                }).catch(() => {});
            }
            return new Promise((ok) => {
                try {
                    google.colab.kernel.invokeFunction(
                        'sign_live_frame', [payload], (html) => {
                            if (html && !closed) status.innerHTML = html;
                            ok();
                        });
                } catch (e) { ok(); }
            });
        };

        const tick = () => {
            const canvas = document.createElement('canvas');
            canvas.width = video.videoWidth || 640;
            canvas.height = video.videoHeight || 480;
            canvas.getContext('2d').drawImage(video, 0, 0);
            send(canvas.toDataURL('image/jpeg', 0.7));
        };

        btnStart.onclick = async () => {
            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: true });
                video.srcObject = stream;
                video.style.display = 'block';
                camHint.textContent = '';
                await video.play();
                btnStart.textContent = '● Live';
                btnStart.disabled = true;
                badge.textContent = '● live';
                badge.style.background = '#e9f2ea';
                badge.style.color = '#3e7a4e';
                badge.style.borderColor = '#b6cfb5';
                timer = setInterval(tick, 250);
            } catch (err) {
                status.innerHTML = '<div class="note">Camera unavailable (' + err.name
                    + '). Check permissions and try again.</div>';
            }
        };
        btnUndo.onclick = () => send('action:undo');
        btnClear.onclick = () => send('action:clear');
        btnDone.onclick = () => {
            closed = true;
            clearInterval(timer);
            clearInterval(grow);
            if (stream) { stream.getVideoTracks().forEach(t => t.stop()); }
            wrap.remove();
            resolve('done');
        };

        const grow = setInterval(() => {
            try { google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true); } catch (e) {}
        }, 1000);
    });
}
"""


def interpreter_final(sentence, frames):
    chips = "".join(chip_html(ch) for ch in sentence)
    text = sentence_text(sentence)
    html = f"""
<style>{UI_CSS}</style>
<div class="liv">
  <div class="liv-head">
    <div>
      <div class="t1">Done signing</div>
      <div class="t2">{frames} frames · {len(sentence)} signs</div>
    </div>
    <div class="liv-badge">finished</div>
  </div>
  <div class="liv-body">
    <div class="liv-panel" style="flex:1 1 100%;min-width:100%;">
      <div class="k">Your sentence</div>
      <div class="sent">{chips or '<div class="empty">(empty sentence)</div>'}</div>
      <textarea class="ta" id="sent-text" readonly rows="2">{text or "—"}</textarea>
      <button class="cp" onclick="copySent()">Copy sentence</button>
    </div>
  </div>
</div>"""

    # The copy button's JavaScript — kept OUTSIDE the f-string because
    # JavaScript braces would confuse Python's f-string parser.
    script = """
<script>
function copySent(){var t=document.getElementById('sent-text');
  t.focus();t.select();t.setSelectionRange(0,999999);
  var ok=false;try{ok=document.execCommand('copy');}catch(e){}
  if(!ok){try{navigator.clipboard.writeText(t.value);}catch(e2){}}
  var b=document.querySelector('.cp');
  b.textContent=ok?'✓ Copied':'Select + Ctrl/Cmd+C';
  setTimeout(function(){b.textContent='Copy sentence';},1400);}
</script>"""
    return html + script


def interpreter():
    """LIVE interpreter — frames stream from the webcam automatically, no
    clicking. A sign is committed only when the SAME prediction comes back
    STABILITY times in a row: hold your hand steady, watch the sentence
    build up word by word."""
    if load_saved_model() is None:
        return

    threshold = STABILITY
    sentence = []                    # the committed signs, in order
    last_committed = None            # don't re-commit the same sign twice
    stable_label = None              # what the model keeps seeing
    stable_count = 0                 # how many frames in a row
    frames = 0
    closed = False                   # stop accepting frames after finishing
    state_lock = threading.Lock()    # frames arrive on another thread

    def process_frame(payload):
        """Handle one incoming payload: a frame's data URL, or an action
        like 'action:undo'. Runs on the bridge/callback thread and returns
        the status HTML fragment to show in the browser."""
        nonlocal sentence, last_committed, stable_label, stable_count, frames
        with state_lock:
            if closed:
                return live_status_html(sentence, None, 0.0, 0, threshold,
                                        None, frames)

            if isinstance(payload, str) and payload.startswith("action:"):
                action = payload.split(":", 1)[1]
                if action == "undo" and sentence:
                    sentence.pop()
                    note = "Undid the last sign"
                elif action == "clear":
                    sentence.clear()
                    note = "Cleared the sentence"
                else:
                    note = None
                last_committed = None
                stable_label, stable_count = None, 0
                return live_status_html(sentence, None, 0.0, 0, threshold,
                                        None, frames, note=note)

            result = detect_hand(decode_data_url(payload))
            if result is None:
                # Hand left the frame — the steady hold is broken, so reset
                # the counter AND release the last commit. That's what lets
                # you repeat a letter (the two P's in "apple"): lower your
                # hand between the two signs and it can be signed again.
                stable_label, stable_count = None, 0
                last_committed = None
                return live_status_html(
                    sentence, None, 0.0, 0, threshold, None, frames,
                    note="no hand — lower it between repeated letters")
            frames += 1

            prediction, confidence = classify_one(result["features"])

            # The stability rule: keep counting while the prediction stays
            # the same — that's the "held steady" part.
            if prediction == stable_label:
                stable_count += 1
            else:
                stable_label, stable_count = prediction, 1

            commit = None
            if stable_count >= threshold and prediction != last_committed:
                token, action = sign_token(prediction)
                if action == "backspace":
                    if sentence:
                        sentence.pop()
                    commit = "backspace"
                elif action == "add":
                    sentence.append(token)
                    commit = "space" if token == " " else token
                # action == "ignore" (NOTHING): don't commit anything
                last_committed = prediction
                stable_label, stable_count = None, 0

            return live_status_html(sentence, prediction, confidence,
                                    stable_count, threshold, commit, frames)

    transport = _live_transport()
    display(HTML(f"<style>{UI_DARK_CSS}</style><style>{UI_CSS}</style>"))

    if transport == "colab":
        # Colab: frames come in through a registered callback (the kernel
        # keeps serving them while eval_js below blocks).
        try:
            from google.colab import output as colab_output
            colab_output.register_callback(
                "sign_live_frame",
                lambda payload, send_result: send_result(process_frame(payload)))
        except Exception as error:
            print(f"Couldn't set up the live bridge: {error}")
            return
    else:
        # Local runner: frames POST to /api/frame on the bridge server.
        from google.colab import output as colab_output
        register = getattr(colab_output, "register_frame_handler", None)
        if register is None:
            print("Live streaming needs the local bridge — start this through "
                  "run_trainer_locally.py.")
            return
        register(process_frame)

    # Run the browser UI — this blocks until "Finish signing".
    display(Javascript(LIVE_JS.replace("__TRANSPORT__", json.dumps(transport))))
    try:
        eval_js("liveInterpreter()")
    finally:
        closed = True   # ignore any last in-flight frame

    clear_output(wait=True)
    display(HTML(interpreter_final(sentence, frames)))


# ==============================================================
#  PART 12 — NETWORK SETTINGS (GUI)
#  --------------------------------
#  Change the hidden layers / neurons without touching the code:
#  a small form appears, you pick a preset or type sizes, and the
#  next training run uses them.
# ==============================================================
NETWORK_SETTINGS_JS = r"""
function networkSettings() {
    return new Promise((resolve) => {
        const wrap = document.createElement('div');
        wrap.className = 'sl-ui';
        wrap.style.cssText = 'max-width:520px;';
        const title = document.createElement('div');
        title.innerHTML = '<b>Network settings</b>';
        title.style.cssText = 'font-size:17px;font-weight:700;color:var(--text);margin-bottom:4px;';
        const sub = document.createElement('div');
        sub.textContent = '63 inputs → your hidden layers → one output per sign. Pick a preset or type your own.';
        sub.className = 'hint';
        sub.style.cssText = 'margin-bottom:16px;';

        const lbl1 = document.createElement('div');
        lbl1.textContent = '1 · Preset';
        lbl1.className = 'label';
        const preset = document.createElement('select');
        preset.className = 'field';
        preset.style.cssText = 'margin-bottom:14px;';
        const presets = [
            { name: 'Small — 1 layer [64]', layers: '64' },
            { name: 'Medium — 2 layers [128, 64]', layers: '128, 64' },
            { name: 'Large — 2 layers [256, 128]', layers: '256, 128' },
            { name: 'Big — 3 layers [256, 128, 64]', layers: '256, 128, 64' },
            { name: 'Custom (type your own below)', layers: '__CURRENT__' },
        ];
        for (const p of presets) {
            const opt = document.createElement('option');
            opt.value = p.layers;
            opt.textContent = p.name;
            preset.appendChild(opt);
        }
        preset.value = '__CURRENT__';

        const lbl2 = document.createElement('div');
        lbl2.textContent = '2 · Hidden layers & neurons (comma-separated)';
        lbl2.className = 'label';
        const layersInput = document.createElement('input');
        layersInput.value = __CURRENT_ARCH__;
        layersInput.className = 'field mono';
        layersInput.style.cssText = 'margin-bottom:14px;';
        preset.onchange = () => {
            if (preset.value !== '__CURRENT__') { layersInput.value = preset.value; }
        };

        const lbl3 = document.createElement('div');
        lbl3.textContent = '3 · Training settings';
        lbl3.className = 'label';
        const grid = document.createElement('div');
        grid.style.cssText = 'display:flex;gap:10px;margin-bottom:4px;';
        const mkField = (label, val) => {
            const box = document.createElement('div');
            box.style.cssText = 'flex:1;';
            const lab = document.createElement('div');
            lab.textContent = label;
            lab.className = 'label';
            const inp = document.createElement('input');
            inp.value = val;
            inp.className = 'field mono';
            box.append(lab, inp);
            return { box: box, input: inp };
        };
        const maxIterField = mkField('max_iter (epochs)', __MAX_ITER__);
        const lrField = mkField('learning rate', __LR__);
        grid.append(maxIterField.box, lrField.box);
        const maxIterInput = maxIterField.input;
        const lrInput = lrField.input;

        const row = document.createElement('div');
        row.className = 'row';
        row.style.cssText = 'margin-top:16px;';
        const save = document.createElement('button');
        save.textContent = 'Save settings';
        save.className = 'btn primary';
        const cancel = document.createElement('button');
        cancel.textContent = 'Cancel';
        cancel.className = 'btn';
        save.onclick = () => {
            wrap.remove();
            resolve({ layers: layersInput.value, max_iter: maxIterInput.value, lr: lrInput.value });
        };
        cancel.onclick = () => { wrap.remove(); resolve({ action: 'cancel' }); };
        row.append(save, cancel);

        wrap.append(title, sub, lbl1, preset, lbl2, layersInput, lbl3, grid, row);
        document.body.appendChild(wrap);
        try { google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true); } catch (e) {}
    });
}
"""


def network_settings():
    """Form to change layers/neurons + training settings from the GUI."""
    global HIDDEN_LAYERS, MAX_ITER, LEARNING_RATE

    current = ", ".join(str(h) for h in HIDDEN_LAYERS)
    js = (NETWORK_SETTINGS_JS
          .replace("__CURRENT_ARCH__", json.dumps(current))
          .replace("__MAX_ITER__", json.dumps(MAX_ITER))
          .replace("__LR__", json.dumps(LEARNING_RATE)))
    display(HTML(f"<style>{UI_DARK_CSS}</style>"))  # dark-mode friendly
    display(Javascript(js))
    result = eval_js_json("networkSettings()")

    if result.get("action") == "cancel" or "layers" not in result:
        print("Settings unchanged.")
        return

    try:
        new_layers = [int(part.strip()) for part in result["layers"].split(",") if part.strip()]
        new_iter = int(result["max_iter"])
        new_lr = float(result["lr"])
    except (ValueError, TypeError):
        print("Couldn't read those numbers — please try again.")
        return

    if not new_layers or any(n < 1 for n in new_layers) or len(new_layers) > 6:
        print("Layers must be 1–6 positive numbers, e.g. '128, 64'.")
        return
    if new_iter < 1:
        print("max_iter must be at least 1.")
        return
    if new_lr <= 0:
        print("Learning rate must be greater than 0.")
        return

    HIDDEN_LAYERS, MAX_ITER, LEARNING_RATE = new_layers, new_iter, new_lr

    # Persist the choice so it survives re-running the app and restarts
    with open(SETTINGS_FILE, "w") as f:
        json.dump({"hidden_layers": HIDDEN_LAYERS, "max_iter": MAX_ITER,
                   "learning_rate": LEARNING_RATE}, f, indent=2)

    arch = " → ".join(str(h) for h in HIDDEN_LAYERS)
    print(f"Saved — architecture now: 63 → {arch} → signs")
    print(f"   max_iter = {MAX_ITER} · learning rate = {LEARNING_RATE}")
    print("   Now pick 'Train on my signs' or 'Train on Kaggle A–Z'.")


def download_model():
    """Save the trained model (asl_model.pkl) to your computer."""
    if not os.path.exists(MODEL_FILE):
        print(f"No {MODEL_FILE} yet — train a model first from the menu.")
        return
    size_kb = os.path.getsize(MODEL_FILE) / 1024.0
    print(f"Sending {MODEL_FILE} ({size_kb:.0f} KB) to your computer...")
    print("A 'Downloading…' popup should appear at the top of the page — "
          "then check your Downloads folder.")
    try:
        files.download(MODEL_FILE)
        print("Sent! Saved to your computer's Downloads folder.")
    except Exception as error:
        print("The auto-download didn't start:", error)
        print("Instead, open the files panel (folder icon on the left), "
              f"right-click {MODEL_FILE}, and pick 'Download'.")


def export_torch_model(download=True):
    """Export the trained weights as a .pt file (PyTorch).

    The .pt bundle is meant to be used with the run_asl_model.py
    script on your computer. It contains the same weights as
    asl_model.pkl, plus the scaler and class names.
    """
    global trained_model, trained_scaler, trained_classes
    if trained_model is None:
        # No model in memory — grab the saved one if it exists
        if os.path.exists(MODEL_FILE):
            try:
                bundle = joblib.load(MODEL_FILE)
                trained_model = bundle["model"]
                trained_scaler = bundle["scaler"]
                trained_classes = bundle["classes"]
            except Exception as error:
                print(f"Couldn't load {MODEL_FILE}:", error)
                return
        else:
            print(f"No {MODEL_FILE} yet — train a model first from the menu.")
            return

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("PyTorch isn't installed in this session.")
        print("Run `!pip install -q torch` once, then re-run this option.")
        return

    model = trained_model
    scaler = trained_scaler
    sign_names = list(trained_classes)

    if hasattr(model, "coefs_"):
        # Old sklearn model (from before the PyTorch switch) — convert
        # its weights. sklearn stores weights as (in, out) per layer;
        # PyTorch Linear wants (out, in) — hence the transpose.
        hidden = list(model.hidden_layer_sizes)
        n_output = 1 if model.out_activation_ == "logistic" else len(sign_names)
        layers, in_features = [], 63
        for h in hidden:
            layers.append(nn.Linear(in_features, h))
            if model.activation == "relu":
                layers.append(nn.ReLU())
            elif model.activation == "tanh":
                layers.append(nn.Tanh())
            # 'identity' adds no activation layer
            in_features = h
        layers.append(nn.Linear(in_features, n_output))
        torch_mlp = nn.Sequential(*layers)
        with torch.no_grad():
            linear_idx = 0  # every Linear is followed by an activation
            for coef, intercept in zip(model.coefs_, model.intercepts_):
                linear = torch_mlp[linear_idx]
                linear.weight.copy_(torch.tensor(np.asarray(coef).T))
                linear.bias.copy_(torch.tensor(np.asarray(intercept)))
                linear_idx += 2
        out_activation = model.out_activation_
    else:
        # Native PyTorch model — export it exactly as trained
        torch_mlp = model
        linears = [layer for layer in model if isinstance(layer, nn.Linear)]
        hidden = [layer.in_features for layer in linears][1:]  # drop the 63
        n_output = linears[-1].out_features
        out_activation = "softmax"

    torch.save({
        "hidden_layers": hidden,
        "classes": sign_names,
        "n_features": 63,
        "n_output": n_output,
        "out_activation": out_activation,  # 'softmax' / 'logistic'
        "scaler_mean": np.asarray(scaler.mean_, dtype=float),
        "scaler_scale": np.asarray(scaler.scale_, dtype=float),
        "state_dict": torch_mlp.state_dict(),
    }, TORCH_FILE)

    print(f"Exported → {TORCH_FILE} "
          f"({os.path.getsize(TORCH_FILE) / 1024.0:.0f} KB) — "
          f"63 → {' → '.join(str(h) for h in hidden)} → "
          f"{len(sign_names)} signs")
    if download:
        try:
            files.download(TORCH_FILE)
            print("Sent to your computer — use run_asl_model.py with it.")
        except Exception:
            print("   (download didn't start — grab it from the files panel)")


# ==============================================================
#  PART 13 — THE MAIN MENU
# ==============================================================
def _icon(inner):
    """Wrap Feather-style icon markup in a stroke <svg> for the menu."""
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            f'{inner}</svg>')


MENU_ITEMS = [
    {"action": "record",
     "label": "Record my signs",
     "desc": f"Webcam samples for every sign in MY_SIGNS = {MY_SIGNS} → "
             f"{MY_SIGNS_FILE}",
     "icon": _icon('<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/>')},
    {"action": "train_mine",
     "label": "Train on my signs",
     "desc": f"MLP on {MY_SIGNS_FILE} (record some signs first)",
     "icon": _icon('<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>')},
    {"action": "train_folder",
     "label": "Train on a folder",
     "desc": "Each subfolder is one sign (A/, 1/, hello/) → converts + trains",
     "icon": _icon('<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>')},
    {"action": "train_kaggle",
     "label": "Train on Kaggle A–Z",
     "desc": "Downloads the 26-letter ASL dataset and trains on it",
     "icon": _icon('<circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>')},
    {"action": "settings",
     "label": "Network settings",
     "desc": "Change hidden layers and neurons from a form",
     "icon": _icon('<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>')},
    {"action": "download",
     "label": "Download my model",
     "desc": f"Save the trained weights ({MODEL_FILE}) to your computer",
     "icon": _icon('<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>')},
    {"action": "export_pt",
     "label": "Export as .pt (PyTorch)",
     "desc": "Export asl_model.pt to run the model locally (run_asl_model.py)",
     "icon": _icon('<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>')},
    {"action": "live",
     "label": "Live interpreter",
     "desc": f"Sign letters; each is added once held steady {STABILITY}×",
     "icon": _icon('<path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/><line x1="8" y1="23" x2="16" y2="23"/>')},
]

MENU_JS = r"""
function mainMenu() {
    return new Promise((resolve) => {
        const wrap = document.createElement('div');
        wrap.className = 'sl-ui menu';
        const head = document.createElement('div');
        head.className = 'menu-head';
        head.innerHTML = '<div class="t">What would you like to do?</div>'
            + '<div class="s">Train a model on your hand signs, export it, or interpret live.</div>';
        const grid = document.createElement('div');
        grid.className = 'menu-grid';
        const items = __MENU__;
        for (const it of items) {
            const card = document.createElement('button');
            card.className = 'menu-card';
            card.innerHTML = '<div class="ic">' + it.icon + '</div>'
                + '<div><div class="l">' + it.label + '</div>'
                + '<div class="d">' + it.desc + '</div></div>';
            card.onclick = () => { wrap.remove(); resolve(it.action); };
            grid.appendChild(card);
        }
        wrap.append(head, grid);
        document.body.appendChild(wrap);
        try { google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true); } catch (e) {}
    });
}
"""


def main_menu():
    """Show the menu buttons and wait for a click."""
    display(HTML(f"<style>{UI_DARK_CSS}</style>"))  # dark-mode friendly
    js = MENU_JS.replace("__MENU__", json.dumps(MENU_ITEMS))
    display(Javascript(js))
    return eval_js_json("mainMenu()").get("action")


# --- Run the menu and dispatch ---
try:
    choice = main_menu()
except Exception as error:
    print("The menu couldn't load:", error)
    print("Re-run the app to try again.")
    choice = ""

if choice == "record":
    record_signs()
elif choice == "train_mine":
    train_my_signs()
elif choice == "train_folder":
    train_my_folder()
elif choice == "train_kaggle":
    train_kaggle_asl()
elif choice == "settings":
    network_settings()
elif choice == "download":
    download_model()
elif choice == "export_pt":
    export_torch_model()
elif choice == "live":
    interpreter()
else:
    print("Re-run the app to open the menu.")
