# =====================================================================
#  Hand Landmark Studio — ALL IN ONE (file version)
#  The same app as the paste-ready cell, but as a standalone file.
#
#  SETUP — run ONCE before this file (the only thing not included):
#
#    !pip install -q mediapipe opencv-python-headless
#    !wget -q -O hand_landmarker.task \
#      https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
#
#  HOW TO RUN:
#    1. Upload this file to Colab and run:  %run hand_landmarks_all_in_one.py
#    2. Paste the whole file into one cell and run it.
# =====================================================================

#  HAND LANDMARK STUDIO — all in one cell
#  --------------------------------------
#  A little app that:
#    1. Lets you take a photo (webcam or file upload)
#    2. Uses MediaPipe to find the 21 landmarks of your hand
#    3. Normalizes them into 63 numbers (the features an ML
#       model would train on later)
#    4. Draws a skeleton on the photo and shows a nice report
#
#  The "backend" is the Python code below that runs the model.
#  The "frontend" is the HTML report it builds — it appears
#  right here inside Colab, no separate app needed.
#
#  HOW TO USE:
#  Run the SETUP cell once, then run this cell:
#
#    !pip install -q mediapipe opencv-python-headless
#    !wget -q -O hand_landmarker.task \
#      https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
# ==============================================================

# ==============================================================
#  PART 0 — IMPORTS
# ==============================================================
import base64          # for turning image bytes into text
import json            # for saving the landmark data
import os              # for checking that files exist
import time            # for timing how fast detection is

import cv2             # OpenCV: reading and editing images
import mediapipe as mp # Google's hand-landmark model
import numpy as np     # for math on the landmark coordinates

from IPython.display import display, HTML, Javascript, clear_output
from google.colab import files          # for the upload button
from google.colab.output import eval_js # for running JavaScript

# ==============================================================
#  PART 1 — CHECK THAT THE MODEL EXISTS
#  (the setup cell downloads hand_landmarker.task)
# ==============================================================
MODEL_FILE = "hand_landmarker.task"

if not os.path.exists(MODEL_FILE):
    print("Model file not found!")
    print("Run the SETUP cell first so it can download hand_landmarker.task.")
    raise SystemExit(1)  # stop here before anything else breaks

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
        base_options=BaseOptions(model_asset_path=MODEL_FILE),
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
#  Result: 21 points x 3 numbers = 63 features, ready for an ML
#  classifier later (this is the same vector sign-language models use).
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
#  PART 7 — THE REPORT (our "frontend")
#  ------------------------------------
#  We build the whole report as HTML and hand it to Colab with
#  display(HTML(...)). It shows:
#    - the photo with the skeleton
#    - stat cards (hand, confidence, latency, scale)
#    - the 63-number feature vector, with Copy / Download buttons
#    - a card for every joint with its X, Y, Z values
# ==============================================================

# The stylesheet — one big string with all the styling.
REPORT_CSS = """
.report{font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
  background:linear-gradient(160deg,#0d1117 0%,#11141c 60%,#141018 100%);
  color:#e6e8ee;border:1px solid #232a36;border-radius:18px;padding:22px;
  max-width:980px;margin:10px 0;}
.report h1{font-size:19px;margin:0;letter-spacing:-0.3px;}
.report .sub{font-size:12px;color:#8b93a3;margin-top:2px;}
.report .head{display:flex;align-items:center;gap:12px;margin-bottom:16px;}
.report .badge{margin-left:auto;background:rgba(16,185,129,.12);color:#34d399;
  border:1px solid rgba(16,185,129,.35);border-radius:999px;padding:5px 12px;
  font-size:12px;font-weight:600;white-space:nowrap;}
.report .cols{display:flex;gap:16px;flex-wrap:wrap;}
.report img{border-radius:12px;border:1px solid #232a36;max-width:430px;width:100%;}
.report .panel{flex:1;min-width:280px;display:flex;flex-direction:column;gap:10px;}
.report .grid2{display:grid;grid-template-columns:1fr 1fr;gap:10px;}
.report .stat{background:#151a24;border:1px solid #232a36;border-radius:12px;padding:10px 12px;}
.report .stat .k{font-size:10px;letter-spacing:.8px;text-transform:uppercase;color:#8b93a3;}
.report .stat .v{font-size:17px;font-weight:700;margin-top:2px;}
.report .stat .h{font-size:11px;color:#8b93a3;margin-top:1px;}
.report .toolbar{background:#151a24;border:1px solid #232a36;border-radius:12px;padding:12px;}
.report .toolbar .t{font-size:12px;color:#8b93a3;margin-bottom:8px;}
.report .btn{background:linear-gradient(135deg,#38bdf8,#a78bfa);color:#0b0d12;border:none;
  border-radius:8px;padding:7px 14px;font-size:12px;font-weight:700;cursor:pointer;margin-right:8px;}
.report .btn.ghost{background:#1c2230;color:#c9d1de;border:1px solid #2a3345;}
.report textarea{width:100%;height:120px;margin-top:10px;background:#0b0e14;color:#9ad1f5;
  border:1px solid #232a36;border-radius:8px;font-family:ui-monospace,Menlo,Consolas,monospace;
  font-size:11px;padding:8px;resize:vertical;box-sizing:border-box;}
.report .joints{display:grid;grid-template-columns:repeat(auto-fill,minmax(215px,1fr));
  gap:8px;margin-top:10px;}
.report .joint{background:#151a24;border:1px solid #232a36;border-radius:10px;padding:8px 10px;}
.report .joint .nm{font-size:11px;font-weight:600;margin-bottom:6px;}
.report .joint .idx{display:inline-grid;place-items:center;width:17px;height:17px;
  border-radius:5px;background:#1f2733;font-family:ui-monospace,monospace;font-size:10px;
  margin-right:6px;}
.report .vals{display:grid;grid-template-columns:1fr 1fr 1fr;gap:5px;}
.report .vals div{font-family:ui-monospace,monospace;font-size:10px;background:#0b0e14;
  border-radius:6px;padding:4px 5px;text-align:center;}
.report .x{color:#38bdf8;}.report .y{color:#34d399;}.report .z{color:#a78bfa;}
.report .legend{display:flex;gap:14px;flex-wrap:wrap;font-size:11px;color:#8b93a3;margin-top:12px;}
.report .legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;}
.report .note{font-size:11px;color:#6b7280;margin-top:12px;}
"""

# Same finger colors, but in hex form (HTML uses #rrggbb)
FINGER_COLORS_HEX = {
    "thumb": "#38bdf8",
    "index": "#34d399",
    "middle": "#fbbf24",
    "ring": "#a78bfa",
    "pinky": "#fb7185",
}


def make_stat_cards(result):
    """The four little stat boxes at the top of the report."""
    hand = result["handedness"]
    confidence = result["confidence"]
    latency = result["latency_ms"]
    scale = result["scale"]
    return f"""
      <div class="stat"><div class="k">Hand</div><div class="v">{hand}</div>
        <div class="h">{confidence:.0%} confident</div></div>
      <div class="stat"><div class="k">Confidence</div><div class="v">{confidence:.0%}</div>
        <div class="h">detection score</div></div>
      <div class="stat"><div class="k">Latency</div><div class="v">{latency:.0f} ms</div>
        <div class="h">MediaPipe detect</div></div>
      <div class="stat"><div class="k">Scale unit</div><div class="v">{scale:.3f}</div>
        <div class="h">wrist → middle tip</div></div>"""


def make_joint_cards(result):
    """One card for each landmark, with its normalized X, Y, Z values."""
    cards = []
    for i in range(21):
        x, y, z = result["normalized"][i]
        cards.append(f"""
      <div class="joint"><div class="nm"><span class="idx">{i}</span>{LANDMARK_NAMES[i]}</div>
        <div class="vals"><div class="x">X<br><b>{x:.4f}</b></div>
        <div class="y">Y<br><b>{y:.4f}</b></div><div class="z">Z<br><b>{z:.4f}</b></div></div></div>""")
    return "\n".join(cards)


def build_report_html(result, photo_b64):
    """Assemble the full HTML report (plus a small script for the buttons)."""

    confidence = result["confidence"]
    latency = result["latency_ms"]
    features = result["features"]

    # The photo goes into the HTML as base64 text
    photo_html = f'<img src="data:image/png;base64,{photo_b64}" alt="hand with skeleton">'

    # The 63 numbers as one long comma-separated string
    vector_text = ", ".join(f"{value:.4f}" for value in features)

    # The whole report for the JSON download button
    payload = {
        "handedness": result["handedness"],
        "confidence": round(confidence, 4),
        "latency_ms": round(latency, 2),
        "scale": round(result["scale"], 6),
        "raw": [[round(float(v), 6) for v in row] for row in result["raw"]],
        "normalized": [[round(float(v), 6) for v in row]
                       for row in result["normalized"]],
        "features": [round(float(v), 6) for v in features],
    }
    json_text = json.dumps(payload, indent=2)
    # Escape HTML special characters so the JSON displays correctly
    json_escaped = json_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    # The little color key under the photo
    legend = "".join(
        f'<span><i style="background:{color}"></i>{name}</span>'
        for name, color in FINGER_COLORS_HEX.items()
    )

    stat_cards = make_stat_cards(result)
    joint_cards = make_joint_cards(result)

    html = f"""
<style>{REPORT_CSS}</style>
<div class="report">
  <div class="head"><span style="font-size:26px">✋</span>
    <div><h1>Hand Landmark Report</h1>
      <div class="sub">21 landmarks → 63 numbers · MediaPipe Hands · wrist origin, scale = 1</div></div>
    <span class="badge">● {result["handedness"]} · {confidence:.0%}</span></div>
  <div class="cols">
    {photo_html}
    <div class="panel">
      <div class="grid2">{stat_cards}</div>
      <div class="toolbar">
        <div class="t">Normalized feature vector <b>({len(features)})</b> — the same vector a sign-classifier would train on</div>
        <button class="btn" onclick="copyVec()">⧉ Copy</button>
        <button class="btn ghost" onclick="dlJSON()">↓ Download JSON</button>
        <textarea id="vec" readonly spellcheck="false">{vector_text}</textarea>
      </div>
    </div>
  </div>
  <div class="legend">{legend}</div>
  <div style="font-size:13px;font-weight:600;margin-top:18px">Landmarks by joint</div>
  <div class="joints">{joint_cards}</div>
  <div class="note">Detected {result["handedness"].lower()} hand · {latency:.0f} ms · scale {result["scale"]:.3f}. Re-run this cell for a new photo.</div>
</div>
<pre id="json-data" style="display:none">{json_escaped}</pre>"""

    # The JavaScript for the Copy and Download buttons.
    # (Kept OUTSIDE the f-string above — the { } braces in JavaScript
    #  would confuse Python's f-string parser.)
    script = """
<script>
function copyVec(){var t=document.getElementById('vec');t.focus();t.select();t.setSelectionRange(0,999999);
  var ok=false;try{ok=document.execCommand('copy');}catch(e){}
  if(!ok){try{navigator.clipboard.writeText(t.value).then(function(){flash(true);});return;}catch(e2){}}
  flash(ok);}
function flash(ok){var b=document.querySelector('.btn');var o=b.textContent;
  b.textContent=ok?'✓ Copied':'Select + Ctrl/Cmd+C';setTimeout(function(){b.textContent=o;},1400);}
function dlJSON(){var p=document.getElementById('json-data');
  var b=new Blob([p.textContent],{type:'application/json'});
  var a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='hand_landmarks.json';
  document.body.appendChild(a);a.click();setTimeout(function(){URL.revokeObjectURL(a.href);a.remove();},400);}
</script>"""

    return html + script


# ==============================================================
#  PART 8 — TAKING THE PHOTO
#  -------------------------
#  Colab runs our JavaScript inside a sandboxed web page, so the
#  camera needs special permission. To avoid showing nothing when
#  the camera is blocked, we:
#    - show the buttons IMMEDIATELY
#    - only ask for the camera when "Start camera" is clicked
#    - always offer a "Choose a photo" option that needs no
#      camera permission at all
# ==============================================================
def capture_photo():
    js_code = Javascript(r"""
        function capturePhoto() {
            return new Promise((resolve) => {
                // Build the UI (buttons, video area, file picker, error box)
                const wrap = document.createElement('div');
                wrap.style.cssText = 'font-family:system-ui,sans-serif;max-width:520px;';
                const hint = document.createElement('div');
                hint.textContent = 'Option 1 — webcam: click "Start camera", then "Capture frame".';
                hint.style.cssText = 'font-size:13px;color:#444;margin-bottom:8px;';
                const btnCam = document.createElement('button');
                btnCam.textContent = '📸 Start camera';
                btnCam.style.cssText = 'font-size:14px;font-weight:600;padding:8px 16px;border:none;'
                    + 'border-radius:8px;background:#1a73e8;color:#fff;cursor:pointer;margin-right:8px;';
                const btnFile = document.createElement('button');
                btnFile.textContent = '📁 Choose a photo instead';
                btnFile.style.cssText = 'font-size:14px;font-weight:600;padding:8px 16px;border:1px solid #ccc;'
                    + 'border-radius:8px;background:#fff;color:#333;cursor:pointer;';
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

                wrap.append(hint, btnCam, btnFile, video, fileInput, errBox);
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
                        resolve(canvas.toDataURL('image/jpeg', 0.9));
                        return;
                    }
                    // Otherwise, try to start the camera
                    try {
                        stream = await navigator.mediaDevices.getUserMedia({video: true});
                        video.srcObject = stream;
                        video.style.display = 'block';
                        await video.play();
                        btnCam.textContent = '📸 Capture frame';
                        errBox.style.display = 'none';
                    } catch (err) {
                        // Show a clear message instead of leaving the cell empty
                        errBox.textContent = 'Camera unavailable (' + err.name + '). '
                            + "use the 'Choose a photo' button below — it always works.";
                        errBox.style.display = 'block';
                    }
                };
                // The file picker needs no camera permission at all
                btnFile.onclick = () => fileInput.click();
                fileInput.onchange = () => {
                    const file = fileInput.files[0];
                    if (!file) return;
                    const reader = new FileReader();
                    reader.onload = () => { wrap.remove(); resolve(reader.result); };
                    reader.readAsDataURL(file);
                };
            });
        }
    """)
    display(js_code)
    data_url = eval_js("capturePhoto()")  # waits until the user acts
    return base64.b64decode(data_url.split(",")[1])


# ==============================================================
#  PART 9 — PUT IT ALL TOGETHER
# ==============================================================
NO_HAND_HTML = """
<div style="font-family:system-ui;background:#1c1014;color:#fca5a5;border:1px solid #7f1d1d;
  border-radius:12px;padding:16px;max-width:520px;margin:10px 0;">
  <b>No hand detected</b> — make sure your hand is clearly in frame, with good
  lighting, palm facing the camera. Then re-run this cell.
</div>"""


def show_report(image_bytes, source="photo"):
    """Detect the hand, show the report, and save the files."""
    result = detect_hand(image_bytes)
    clear_output(wait=True)  # remove the capture buttons

    # No hand found? Show a helpful message instead of crashing.
    if result is None:
        display(HTML(NO_HAND_HTML))
        return

    # Draw the skeleton, then encode as base64 so it fits in HTML
    skeleton_image = draw_skeleton(result["image_bgr"], result["raw"])
    success, encoded = cv2.imencode(".png", skeleton_image)
    photo_b64 = base64.b64encode(encoded.tobytes()).decode()

    # Show the pretty report
    display(HTML(build_report_html(result, photo_b64)))

    # Save the data — useful later for training a sign classifier
    with open("hand_landmarks.json", "w") as f:
        json.dump({
            "handedness": result["handedness"],
            "confidence": round(result["confidence"], 4),
            "scale": round(result["scale"], 6),
            "raw": [[round(float(v), 6) for v in row] for row in result["raw"]],
            "normalized": [[round(float(v), 6) for v in row]
                           for row in result["normalized"]],
            "features": [round(float(v), 6) for v in result["features"]],
        }, f, indent=2)
    with open("photo.jpg", "wb") as f:
        f.write(image_bytes)
    print(f"Saved: photo.jpg + hand_landmarks.json ({source})")


if __name__ == "__main__":
    # --- The main program: take a photo, then show the report. ---

    try:
        image_bytes = capture_photo()  # webcam, or the "Choose a photo" button
    except Exception as error:
        # If the capture UI itself failed, fall back to a plain file upload
        print("Capture UI failed:", error)
        print("Falling back to file upload — pick a hand photo from your computer.")
        uploaded = files.upload()
        if not uploaded:
            print("No file chosen — nothing to do.")
            raise SystemExit(0)
        file_name, file_data = next(iter(uploaded.items()))
        show_report(file_data, source=f'from "{file_name}"')
    else:
        show_report(image_bytes, source="webcam")
