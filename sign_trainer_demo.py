# ==============================================================
#  SIGN LANGUAGE TRAINER — PART B: THE DEMO
#  -----------------------------------------
#  This cell RUNS the model you trained. It loads asl_model.pkl
#  and opens the live interpreter:
#
#    hold a sign steady -> click Capture -> the letter is added
#    to your sentence once the SAME prediction comes back
#    STABILITY times in a row
#
#  Run the TRAIN cell (PART A) at least once first so that
#  asl_model.pkl exists. After that you can run THIS cell as
#  often as you like — even in a fresh session, as long as the
#  model file is still in the notebook.
#
#  HOW TO USE:
#  Run the SETUP cell once (installs + downloads the model):
#
#    !pip install -q mediapipe opencv-python-headless kagglehub
#    !wget -q -O hand_landmarker.task \
#      https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
#
#  Then run THIS cell — the signing UI appears right away.
# ==============================================================

# ==============================================================
#  PART 0 — IMPORTS (only what the demo needs)
# ==============================================================
import base64          # for turning image bytes into text
import json            # for talking to the JavaScript UI
import os              # for checking that files exist
import threading       # live interpreter frames arrive on another thread
import time            # for timing how fast detection is

import cv2             # OpenCV: reading and editing images
import joblib          # for loading the trained model
import mediapipe as mp # Google's hand-landmark model
import numpy as np     # for math on the landmark coordinates
import torch           # for running the PyTorch model that PART A trains

from IPython.display import HTML, Javascript, clear_output, display
from google.colab.output import eval_js  # for running JavaScript

# -------- things you might want to tweak --------
STABILITY = 3            # frames a sign must be steady before it commits
MODEL_FILE = "asl_model.pkl"  # where the trained model was saved (PART A)

# ==============================================================
#  PART 1 — MAKE SURE THE MEDIAPIPE MODEL IS AROUND (cached)
#  ---------------------------------------------
#  hand_landmarker.task is MediaPipe's hand-finding model. The
#  SETUP cell normally downloads it — but if it's missing (fresh
#  session) we grab it ourselves, once. After that it's cached
#  here and every re-run just reuses it (no re-download).
# ==============================================================
MODEL_FILE_TASK = "hand_landmarker.task"
TASK_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "hand_landmarker/hand_landmarker/float16/1/"
                  "hand_landmarker.task")


def ensure_hand_model():
    """Make sure hand_landmarker.task exists. Downloads it only once,
    then reuses the cached file on every re-run of this cell."""
    if os.path.exists(MODEL_FILE_TASK) and os.path.getsize(MODEL_FILE_TASK) > 0:
        print(f"✅ MediaPipe model cached ({MODEL_FILE_TASK}) — reusing it.")
        return
    print("⬇️ Downloading the MediaPipe hand model (only needed once)...")
    try:
        import urllib.request
        urllib.request.urlretrieve(TASK_MODEL_URL, MODEL_FILE_TASK)
        print(f"✅ Downloaded → {MODEL_FILE_TASK} (cached for later runs)")
    except Exception as error:
        print("Couldn't download the MediaPipe hand model:", error)
        print("Check your internet connection, then re-run this cell.")
        raise SystemExit(1)  # stop here before anything else breaks


ensure_hand_model()

# ==============================================================
#  PART 2 — CREATE THE HAND LANDMARKER
#  (same as the TRAIN cell — the demo needs it to find your hand)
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
#  PART 3 — DETECT THE HAND AND GET THE 63 NUMBERS
#  (same as the TRAIN cell, so live frames match the training data)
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
        "features": normalized.flatten(), # (63,) flat list — what the model reads
        "image_bgr": image_bgr,           # the original photo
    }


# ==============================================================
#  PART 4 — THE CAPTURE UI
#  (same as the TRAIN cell — the buttons you click)
# ==============================================================
UI_DARK_CSS = """
.sl-ui{font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;}
@media (prefers-color-scheme: dark){
  .sl-ui{background:#211c15;color:#e9e3d6;border-radius:10px;padding:12px;}
  .sl-ui div{color:#e9e3d6 !important;}
  .sl-ui input,.sl-ui select{background:#171310 !important;color:#e9e3d6 !important;
    border-color:#3a342a !important;}
  .sl-ui button:not(.sl-primary){background:#2b251d !important;color:#e9e3d6 !important;
    border-color:#3a342a !important;}
  .slapp{background:#241f18 !important;color:#e9e3d6 !important;border-color:#3a342a !important;}
  .slapp .t{color:#a79c89 !important;}
  .slapp .ch{background:#2b251d !important;border-color:#3a342a !important;color:#e9e3d6 !important;}
  .slapp .pill{background:#2b251d !important;border-color:#3a342a !important;color:#e9e3d6 !important;}
  .slapp .dot{background:#3a342a !important;}
  .slapp .ta{background:#171310 !important;color:#e9e3d6 !important;border-color:#3a342a !important;}
}
"""

CAPTURE_JS = r"""
function captureUI() {
    return new Promise((resolve) => {
        // Build the UI (hint, buttons, video area, file picker, error box)
        const wrap = document.createElement('div');
        wrap.className = 'sl-ui';
        wrap.style.cssText = 'font-family:system-ui,sans-serif;max-width:560px;';
        const hint = document.createElement('div');
        hint.textContent = __TITLE__;
        hint.style.cssText = 'font-size:13px;color:#333;margin-bottom:8px;';
        const row = document.createElement('div');
        row.style.cssText = 'display:flex;gap:8px;flex-wrap:wrap;';
        const btnCam = document.createElement('button');
        btnCam.textContent = 'Start camera';
        btnCam.style.cssText = 'font-size:14px;font-weight:600;padding:8px 16px;border:none;'
            + 'border-radius:6px;background:#b4512b;color:#fff;cursor:pointer;';
        btnCam.className = 'sl-primary';  // stays warm in dark mode
        const btnFile = document.createElement('button');
        btnFile.textContent = 'Choose a photo';
        btnFile.style.cssText = 'font-size:14px;font-weight:600;padding:8px 16px;border:1px solid #d9d2c3;'
            + 'border-radius:6px;background:#fff;color:#2b251e;cursor:pointer;';
        const errBox = document.createElement('div');
        errBox.style.cssText = 'display:none;margin-top:8px;font-size:12px;color:#b00020;'
            + 'background:#fdecea;border:1px solid #f5c6cb;border-radius:8px;padding:8px;';
        const video = document.createElement('video');
        video.style.cssText = 'display:none;max-width:480px;border-radius:10px;margin-top:10px;';
        video.playsInline = true;
        video.muted = true;
        const fileInput = document.createElement('input');
        fileInput.type = 'file';
        fileInput.accept = 'image/*';
        fileInput.style.display = 'none';

        // Extra buttons (undo / clear / done) come from Python
        const extra = __BUTTONS__;
        const extraBtns = [];
        for (const b of extra) {
            const btn = document.createElement('button');
            btn.textContent = b.label;
            btn.style.cssText = 'font-size:14px;font-weight:600;padding:8px 16px;'
                + 'border:1px solid #d9d2c3;border-radius:6px;background:#fff;color:#2b251e;cursor:pointer;';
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
                // Show a clear message instead of leaving the cell empty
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
#  PART 5 — LOAD THE TRAINED MODEL
# ==============================================================
trained_model = None      # the MLP, trained in PART A
trained_scaler = None     # standardizes the 63 numbers (mean 0, std 1)
trained_classes = []      # the sign names, in the model's order


def load_saved_model():
    """Load asl_model.pkl so the demo can predict with it."""
    global trained_model, trained_scaler, trained_classes
    if not os.path.exists(MODEL_FILE):
        print(f"{MODEL_FILE} not found!")
        print("Run the TRAIN cell (PART A) first to train and save a model.")
        return None
    bundle = joblib.load(MODEL_FILE)
    trained_model = bundle["model"]
    trained_scaler = bundle["scaler"]
    trained_classes = bundle["classes"]
    print(f"📂 Loaded {MODEL_FILE}: {len(trained_classes)} signs → "
          f"{trained_classes}")
    print("Start signing! Hold a letter steady, click Capture.")
    return trained_model


def classify_one(features):
    """Turn one 63-number vector into (predicted sign, confidence)."""
    if trained_model is None:
        raise RuntimeError("No trained model loaded.")
    vector = trained_scaler.transform(
        np.asarray(features, dtype=float).reshape(1, -1))
    if hasattr(trained_model, "predict_proba"):
        # Old model trained before the PyTorch switch (sklearn)
        probabilities = trained_model.predict_proba(vector)[0]
    else:
        # PyTorch model — forward pass, then softmax for probabilities
        x = torch.tensor(vector, dtype=torch.float32)
        with torch.no_grad():
            logits = trained_model(x)[0]
        probabilities = torch.softmax(logits, dim=0).numpy()
    best = int(np.argmax(probabilities))
    return trained_classes[best], float(probabilities[best])


# ==============================================================
#  PART 6 — THE INTERPRETER UI
# ==============================================================
UI_CSS = """
.slapp{font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
  background:#fbf9f5;color:#2b251e;border:1px solid #e7e1d3;border-radius:10px;padding:18px;
  max-width:640px;margin:10px 0;}
.slapp .t{font-size:12px;color:#71695c;margin-top:6px;}
.slapp .big{font-size:15px;font-weight:700;color:#2b251e;}
.slapp .sent{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0;}
.slapp .ch{background:#fff;border:1px solid #d9d2c3;border-radius:6px;
  padding:4px 12px;font-size:20px;font-weight:700;letter-spacing:2px;color:#2b251e;}
.slapp .ch.new{background:#e9f2ea;border-color:#b6cfb5;color:#3e7a4e;}
.slapp .pill{display:inline-block;background:#fff;border:1px solid #d9d2c3;
  border-radius:6px;padding:3px 10px;font-size:13px;font-weight:600;color:#2b251e;}
.slapp .dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:#e0dacb;margin-left:4px;}
.slapp .dot.on{background:#b4512b;}
.slapp .ta{width:100%;background:#fff;color:#2b251e;border:1px solid #d9d2c3;border-radius:6px;
  font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;padding:8px;margin:8px 0;
  resize:vertical;box-sizing:border-box;}
.slapp .cp{background:#b4512b;color:#fff;border:none;
  border-radius:6px;padding:8px 16px;font-size:13px;font-weight:600;cursor:pointer;margin-top:10px;}
.slapp .cp:hover{background:#9c4223;}
"""

NO_HAND_HTML = """
<style>{css}</style>
<div class="slapp" style="border-color:#d9b6ad">
  <div class="big" style="color:#a23c2e">No hand detected</div>
  <div class="t">Make sure your hand is clearly in frame, with good lighting,
  palm facing the camera. Then try again.</div>
</div>""".format(css=UI_CSS)


def live_status_html(sentence, prediction, confidence,
                     stable_count, threshold, commit, frames, note=None):
    """The status card for the LIVE interpreter — a small HTML fragment
    (no <style>, that's already on the page) refreshed every frame."""
    chips = ""
    for i, ch in enumerate(sentence):
        highlight = (commit is not None and i == len(sentence) - 1)
        chips += f'<span class="ch {"new" if highlight else ""}">{ch}</span>'
    dots = "".join(
        f'<span class="dot {"on" if i < stable_count else ""}"></span>'
        for i in range(threshold)
    )
    if prediction is None:
        seeing = '<span class="t">(no prediction yet)</span>'
    else:
        seeing = (f'Seeing: <span class="pill">{prediction} · {confidence:.0%}</span>'
                  f' &nbsp;steady {stable_count}/{threshold} {dots}')
    commit_line = (f'<div class="t" style="color:#3e7a4e">✓ committed '
                   f'<b>{commit}</b></div>' if commit else "")
    note_line = f'<div class="t" style="color:#a23c2e">{note}</div>' if note else ""
    empty = '<span class="t">(nothing yet — hold a sign steady)</span>'
    return f"""
<div class="slapp">
  <div class="t">Your sentence · {len(sentence)} signs · {frames} frames</div>
  <div class="sent">{chips or empty}</div>
  <div>{seeing}</div>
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
#  is swapped for "local" or "colab" when the cell runs.
LIVE_JS = r"""
function liveInterpreter() {
    return new Promise((resolve) => {
        const TRANSPORT = __TRANSPORT__;
        const wrap = document.createElement('div');
        wrap.className = 'sl-ui';
        wrap.style.cssText = 'font-family:system-ui,sans-serif;max-width:640px;';
        const title = document.createElement('div');
        title.innerHTML = '<b>Live interpreter</b>';
        title.style.cssText = 'font-size:16px;font-weight:700;margin-bottom:4px;';
        const sub = document.createElement('div');
        sub.textContent = 'No clicking: frames are checked automatically. A sign '
            + 'commits once the SAME prediction comes back N times in a row. '
            + 'Lower your hand to sign the same letter again (the two Ps in "apple").';
        sub.style.cssText = 'font-size:12px;color:#666;margin-bottom:8px;';
        const video = document.createElement('video');
        video.style.cssText = 'display:none;max-width:480px;width:100%;'
            + 'border-radius:10px;margin-top:6px;background:#000;';
        video.playsInline = true;
        video.muted = true;
        const status = document.createElement('div');
        status.innerHTML = '<div class="t">Start the camera, then hold a sign steady.</div>';
        const row = document.createElement('div');
        row.style.cssText = 'display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;';
        const btnStart = document.createElement('button');
        btnStart.textContent = 'Start camera';
        btnStart.className = 'sl-primary';
        btnStart.style.cssText = 'font-size:14px;font-weight:600;padding:8px 16px;'
            + 'border:none;border-radius:6px;background:#b4512b;color:#fff;cursor:pointer;';
        const btnUndo = document.createElement('button');
        btnUndo.textContent = 'Undo last';
        btnUndo.style.cssText = 'font-size:13px;font-weight:600;padding:8px 14px;'
            + 'border:1px solid #d9d2c3;border-radius:6px;background:#fff;color:#2b251e;cursor:pointer;';
        const btnClear = document.createElement('button');
        btnClear.textContent = 'Clear all';
        btnClear.style.cssText = 'font-size:13px;font-weight:600;padding:8px 14px;'
            + 'border:1px solid #d9d2c3;border-radius:6px;background:#fff;color:#2b251e;cursor:pointer;';
        const btnDone = document.createElement('button');
        btnDone.textContent = 'Finish signing';
        btnDone.style.cssText = 'font-size:13px;font-weight:600;padding:8px 14px;'
            + 'border:1px solid #d9d2c3;border-radius:6px;background:#fff;color:#2b251e;cursor:pointer;';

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
                await video.play();
                btnStart.textContent = '● Live — hold your sign';
                btnStart.disabled = true;
                btnStart.style.opacity = '0.7';
                timer = setInterval(tick, 250);
            } catch (err) {
                status.innerHTML = '<div class="t" style="color:#fca5a5">Camera unavailable ('
                    + err.name + '). Refresh and try again.</div>';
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

        row.append(btnStart, btnUndo, btnClear, btnDone);
        wrap.append(title, sub, video, status, row);
        document.body.appendChild(wrap);
        try { google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true); } catch (e) {}
        const grow = setInterval(() => {
            try { google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true); } catch (e) {}
        }, 1000);
    });
}
"""


def interpreter_final(sentence, frames):
    chips = "".join(f'<span class="ch">{ch}</span>' for ch in sentence)
    text = " ".join(sentence) if sentence else "—"
    html = f"""
<style>{UI_CSS}</style>
<div class="slapp">
  <div class="big">Done signing — {frames} frames, {len(sentence)} signs</div>
  <div class="sent">{chips or '(empty sentence)'}</div>
  <textarea class="ta" id="sent-text" readonly rows="2">{text}</textarea>
  <button class="cp" onclick="copySent()">Copy sentence</button>
  <div class="t">Tip: change STABILITY at the top of this cell and re-run to
  make the rule stricter (fewer accidental letters) or looser (faster).</div>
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


# ==============================================================
#  PART 7 — THE DEMO
#  ---------------------------------
#  Hold a sign, click Capture. The model predicts a letter. The
#  letter is only ADDED to the sentence once the SAME prediction
#  comes back STABILITY times in a row — that's the "held steady"
#  rule. Watch the caption build up word by word.
# ==============================================================
def interpreter():
    """LIVE interpreter — frames stream from the webcam automatically, no
    clicking. A sign is committed only when the SAME prediction comes back
    STABILITY times in a row: hold your hand steady, watch the sentence
    build up word by word."""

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
                sentence.append(prediction)   # hold was steady → add the sign
                last_committed = prediction
                stable_label, stable_count = None, 0
                commit = prediction

            return live_status_html(sentence, prediction, confidence,
                                    stable_count, threshold, commit, frames)

    transport = _live_transport()
    display(HTML(f"<style>{UI_DARK_CSS}</style><style>{UI_CSS}</style>"))

    if transport == "colab":
        # Colab: frames come in through a registered callback (the kernel
        # keeps serving them while eval_js below blocks this cell).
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

    # Run the browser UI — this blocks until "🏁 Finish signing".
    display(Javascript(LIVE_JS.replace("__TRANSPORT__", json.dumps(transport))))
    try:
        eval_js("liveInterpreter()")
    finally:
        closed = True   # ignore any last in-flight frame

    clear_output(wait=True)
    display(HTML(interpreter_final(sentence, frames)))


# --- Run the demo: load the model, then sign ---
if load_saved_model() is None:
    print("Nothing to run yet — train a model first with the TRAIN cell "
          "(PART A), then run this cell again.")
else:
    interpreter()
