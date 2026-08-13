#!/usr/bin/env python3
"""
run_asl_model.py — run your trained sign-language model (.pt) on your computer.
================================================================================

The .pt file comes from the Colab trainer: run the TRAIN cell (PART A), then
pick "📦 Export as .pt (PyTorch)" (or it's exported automatically after every
training run) and it downloads to your Downloads folder.

This script rebuilds the exact same neural net from those weights and runs it
LIVE on your webcam — the same 63 hand-landmark numbers, the same scaler, the
same "hold steady N frames" rule. Watch the sentence build up as you sign.

Requirements (run once):
    pip install torch mediapipe opencv-python numpy

Usage:
    python run_asl_model.py                        # live webcam
    python run_asl_model.py --photo hand.jpg       # classify a single photo
    python run_asl_model.py --model my_model.pt --stability 5

Keys in the webcam window:
    q / ESC      quit
    c            clear the sentence
    Backspace    undo the last committed sign
"""

import argparse
import os
import sys
import time
import urllib.request

import numpy as np

# -------- friendly checks for the big dependencies --------
try:
    import cv2
except ImportError:
    sys.exit("OpenCV is missing — install it with:  pip install opencv-python")
try:
    import mediapipe as mp
except ImportError:
    sys.exit("MediaPipe is missing — install it with:  pip install mediapipe")
try:
    import torch
    import torch.nn as nn
except ImportError:
    sys.exit("PyTorch is missing — install it with:  pip install torch  "
             "(the CPU-only version is plenty for this)")

# -------- MediaPipe's hand-finding model (cached locally) --------
TASK_FILE = "hand_landmarker.task"
TASK_URL = ("https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/1/"
            "hand_landmarker.task")

# The 21 landmarks are numbered 0 to 20:
#   0     = wrist      1-4  = thumb      5-8  = index
#   9-12  = middle     13-16 = ring      17-20 = pinky


def ensure_task_file():
    """Download hand_landmarker.task once; reuse the cached copy after that."""
    if os.path.exists(TASK_FILE) and os.path.getsize(TASK_FILE) > 0:
        print(f"✅ MediaPipe model cached ({TASK_FILE}) — reusing it.")
        return
    print("⬇️ Downloading the MediaPipe hand model (only needed once)...")
    urllib.request.urlretrieve(TASK_URL, TASK_FILE)
    print(f"✅ Downloaded → {TASK_FILE} (cached for next time)")


# ==============================================================
#  LOAD THE .pt BUNDLE
# ==============================================================
def load_bundle(path):
    """Load the .pt exported by the Colab trainer.

    Returns (torch_model, meta) where meta has the classes, scaler
    mean/scale, and the final-layer activation type.
    """
    if not os.path.exists(path):
        sys.exit(f"'{path}' not found.\n"
                 f"Export it from Colab first: TRAIN cell → "
                 f"📦 Export as .pt (PyTorch), then put the file here.")
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # very old torch without the weights_only kwarg
        data = torch.load(path, map_location="cpu")

    if "state_dict" not in data:
        sys.exit(f"'{path}' doesn't look like the exported bundle.\n"
                 f"Re-export it from Colab with 📦 Export as .pt (PyTorch) — "
                 f"a raw sklearn .pkl won't work here.")

    hidden = list(data["hidden_layers"])
    classes = list(data["classes"])
    # With exactly 2 signs sklearn trains ONE output neuron + sigmoid;
    # with 3+ signs it's one output per sign + softmax. The exported
    # bundle stores the real output count, so we rebuild it exactly.
    n_output = int(data.get("n_output", len(classes)))

    # Rebuild the same architecture the Colab trainer used:
    #   63 inputs -> hidden layers -> outputs
    layers, in_features = [], 63
    for h in hidden:
        layers.append(nn.Linear(in_features, h))
        layers.append(nn.ReLU())
        in_features = h
    layers.append(nn.Linear(in_features, n_output))
    model = nn.Sequential(*layers)

    model.load_state_dict(data["state_dict"])
    model.eval()

    meta = {
        "classes": classes,
        "out_activation": data.get("out_activation", "softmax"),
        "scaler_mean": np.asarray(data["scaler_mean"], dtype=float),
        "scaler_scale": np.asarray(data["scaler_scale"], dtype=float),
    }
    return model, meta


def predict(model, meta, features):
    """Turn one 63-number vector into (sign name, confidence)."""
    # 1. Standardize with the SAME scaler fit during training
    x = (np.asarray(features, dtype=float) - meta["scaler_mean"]) \
        / meta["scaler_scale"]
    x = torch.tensor(x.reshape(1, -1), dtype=torch.float32)

    # 2. Forward pass
    with torch.no_grad():
        logits = model(x)[0]

    # 3. Turn the raw outputs into probabilities
    if meta["out_activation"] == "logistic":
        # 2-sign model: the single output is the sigmoid probability of
        # the SECOND class; the first class is 1 - p.
        p = float(torch.sigmoid(logits[0]))
        probs = [1.0 - p, p]
    else:                                      # 'softmax' — the usual case
        probs = torch.softmax(logits, dim=0).tolist()

    best = int(np.argmax(probs))
    return meta["classes"][best], float(probs[best])


# ==============================================================
#  MEDIAPIPE HAND DETECTION (same math as the Colab trainer)
# ==============================================================
def make_landmarker():
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    return HandLandmarker.create_from_options(
        HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=TASK_FILE),
            running_mode=RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
        )
    )


def detect_hand(landmarker, frame_bgr):
    """Find the first hand in a BGR frame.

    Returns a dict with the 63 feature numbers (wrist at the origin,
    scaled so wrist -> middle fingertip is length 1) plus the raw
    landmarks for drawing. Returns None if no hand was found.
    """
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    )
    if not result.hand_landmarks:
        return None

    hand = result.hand_landmarks[0]
    raw = np.array([[p.x, p.y, p.z] for p in hand])   # (21, 3)

    # Move the wrist (landmark 0) to the origin, then scale by the
    # wrist -> middle-fingertip (landmark 12) distance. This makes the
    # 63 numbers describe the hand's SHAPE, not where/how big it is.
    normalized = raw - raw[0]
    scale = float(np.linalg.norm(normalized[12]))
    if scale > 1e-6:
        normalized = normalized / scale

    first_score = result.handedness[0][0] if result.handedness else None
    is_left = bool(first_score and "left" in first_score.category_name.lower())

    return {
        "features": normalized.flatten(),          # (63,) — what the model reads
        "raw": raw,                                # for drawing
        "handedness": "Left" if is_left else "Right",
        "confidence": float(first_score.score) if first_score else 0.0,
    }


# ==============================================================
#  LIVE WEBCAM MODE
# ==============================================================
def sign_token(prediction):
    """What a committed prediction means in the sentence:
      - SPACE -> a real space " "
      - DEL / DELETE -> backspace (remove the last sign)
      - NOTHING -> ignore (neutral / resting sign)
      - anything else -> the letter itself"""
    kind = (prediction or "").strip().upper()
    if kind == "SPACE":
        return " ", "add"
    if kind in ("DEL", "DELETE"):
        return None, "backspace"
    if kind == "NOTHING":
        return None, "ignore"
    return prediction, "add"


def draw_frame(frame, result, prediction, confidence,
               sentence, stable_label, stable_count, threshold,
               frames, latency_ms):
    """Paint landmarks + the live prediction + the sentence onto the frame."""
    h, w = frame.shape[:2]

    # Landmark dots
    if result is not None:
        for x, y, _ in result["raw"]:
            px, py = int(x * w), int(y * h)
            cv2.circle(frame, (px, py), 6, (56, 189, 248), -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 6, (10, 10, 10), 2, cv2.LINE_AA)

    # Top-left status panel
    panel = f"Seeing: {prediction}  {confidence:.0%}   ({result['handedness'] if result else 'no hand'})"
    cv2.rectangle(frame, (8, 8), (w - 8, 66), (13, 17, 23), -1)
    cv2.putText(frame, panel, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (125, 211, 252), 2, cv2.LINE_AA)
    cv2.putText(frame, f"frame {frames}  {latency_ms:.0f} ms  "
                       f"steady {stable_count}/{threshold}",
                (18, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (139, 148, 163), 1, cv2.LINE_AA)

    # Bottom sentence bar
    text = "".join(sentence) if sentence else "(sentence empty — hold a sign steady)"
    bar_h = 70
    cv2.rectangle(frame, (0, h - bar_h), (w, h), (13, 17, 23), -1)
    cv2.putText(frame, text, (14, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (56, 189, 248), 2, cv2.LINE_AA)
    cv2.putText(frame, "q/ESC quit · c clear · Backspace undo",
                (14, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (139, 148, 163), 1, cv2.LINE_AA)
    return frame


def run_webcam(model, meta, stability, camera_index):
    """Open the webcam and interpret signs live, frame by frame."""
    print("Opening webcam (press q or ESC in the window to quit)...")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        sys.exit(f"Couldn't open camera {camera_index}. Try --camera 1, "
                 f"or use --photo path.jpg to test on a single image.")

    landmarker = make_landmarker()

    sentence = []            # committed signs, in order
    last_committed = None    # don't commit the same sign twice in a row
    stable_label = None      # what the model keeps seeing
    stable_count = 0         # frames in a row with the same prediction
    frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame lost — stopping.")
            break
        frames += 1
        frame = cv2.flip(frame, 1)   # mirror it, like a selfie view

        start = time.perf_counter()
        result = detect_hand(landmarker, frame)
        latency_ms = (time.perf_counter() - start) * 1000.0

        if result is None:
            prediction, confidence = "—", 0.0
            stable_label, stable_count = None, 0
            last_committed = None   # hand left → the same sign can be signed again
        else:
            prediction, confidence = predict(model, meta, result["features"])
            # The stability rule: keep counting while the prediction holds
            if prediction == stable_label:
                stable_count += 1
            else:
                stable_label, stable_count = prediction, 1
            if stable_count >= stability and prediction != last_committed:
                token, action = sign_token(prediction)
                if action == "backspace":
                    if sentence:
                        sentence.pop()
                elif action == "add":
                    sentence.append(token)
                # action == "ignore" (NOTHING) → don't commit anything
                last_committed = prediction
                stable_label, stable_count = None, 0

        frame = draw_frame(frame, result, prediction, confidence,
                           sentence, stable_label, stable_count,
                           stability, frames, latency_ms)
        cv2.imshow("Sign Language Interpreter", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):          # q or ESC
            break
        elif key == ord("c"):              # clear
            sentence, last_committed = [], None
        elif key in (8, 127):              # Backspace — undo last sign
            if sentence:
                sentence.pop()
            last_committed = None

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n🏁 Done — {frames} frames, sentence: "
          f"{''.join(sentence) if sentence else '(empty)'}")


# ==============================================================
#  SINGLE-PHOTO MODE
# ==============================================================
def run_photo(model, meta, photo_path, show):
    """Classify one photo and print the result."""
    if not os.path.exists(photo_path):
        sys.exit(f"'{photo_path}' not found.")
    frame = cv2.imread(photo_path)
    if frame is None:
        sys.exit(f"Couldn't read '{photo_path}' as an image.")

    landmarker = make_landmarker()
    result = detect_hand(landmarker, frame)
    if result is None:
        print("No hand detected in the photo — make sure the hand is "
              "clearly in frame, palm facing the camera.")
        return

    prediction, confidence = predict(model, meta, result["features"])
    print(f"🤟 Detected: {result['handedness']} hand "
          f"({result['confidence']:.0%} detection confidence)")
    print(f"🎯 Prediction: {prediction}  ({confidence:.0%})")

    if show:
        frame = draw_frame(frame, result, prediction, confidence,
                           [prediction], None, 0, 3, 1, 0.0)
        cv2.imshow("Sign Language Interpreter", frame)
        print("Press any key in the window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ==============================================================
#  MAIN
# ==============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Run your trained sign-language model (.pt) on your "
                    "computer — live webcam or single photo.")
    parser.add_argument("--model", default="asl_model.pt",
                        help="the .pt file exported from Colab "
                             "(default: asl_model.pt)")
    parser.add_argument("--photo", default=None,
                        help="classify a single photo instead of the webcam")
    parser.add_argument("--show", action="store_true",
                        help="with --photo, also open a window showing the result")
    parser.add_argument("--stability", type=int, default=3,
                        help="frames a sign must be held steady before it's "
                             "committed (default: 3)")
    parser.add_argument("--camera", type=int, default=0,
                        help="webcam index to use (default: 0)")
    args = parser.parse_args()

    if args.stability < 1:
        sys.exit("--stability must be at least 1.")

    ensure_task_file()
    model, meta = load_bundle(args.model)
    print(f"📂 Loaded {args.model}: {len(meta['classes'])} signs → "
          f"{meta['classes']}")

    if args.photo:
        run_photo(model, meta, args.photo, args.show)
    else:
        run_webcam(model, meta, args.stability, args.camera)


if __name__ == "__main__":
    main()
