#!/usr/bin/env python3
"""Generate Hand_Landmarks_in_Colab.ipynb — everything renders inside Colab as
a dark HTML report (no React, no server): webcam capture -> MediaPipe detection
-> annotated photo + stats + 63-d vector, all shown in the notebook output."""

import json

CELLS = []

def md(source):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)})

def code(source):
    CELLS.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    })


md(r"""# ✋ Hand Landmark Detection — full UI inside Colab

Everything renders **in this notebook**: snap a photo with your webcam, MediaPipe finds
the **21 landmarks**, and you get a styled report with the annotated photo, stats, and the
normalized **63-dimensional vector** — copy it, download it, done. No React, no server.

**How to run:** *Runtime → Run all* (or run cells in order), then run the last cell to
capture. Re-run it to capture another photo. No camera? Use the upload cell instead.""")


code(r"""#@title 1 · Setup — install & download the model
!pip install -q mediapipe opencv-python-headless
!wget -q -O hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

import base64
import json
import time

import cv2
import numpy as np
import mediapipe as mp
from IPython.display import display, HTML, Javascript, Image, clear_output
from google.colab.output import eval_js

print("Setup complete ✔")""")


code(r"""#@title 2 · Landmarker + detection + overlay drawing
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

landmarker = HandLandmarker.create_from_options(HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5,
))

NAMES = ["Wrist", "Thumb CMC", "Thumb MCP", "Thumb IP", "Thumb Tip",
         "Index MCP", "Index PIP", "Index DIP", "Index Tip",
         "Middle MCP", "Middle PIP", "Middle DIP", "Middle Tip",
         "Ring MCP", "Ring PIP", "Ring DIP", "Ring Tip",
         "Pinky MCP", "Pinky PIP", "Pinky DIP", "Pinky Tip"]

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),
               (10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),
               (17,18),(18,19),(19,20),(0,17)]

# BGR colors (cv2 uses BGR) matching the web app's finger palette
FINGER_BGR = {
    "thumb":  (248, 189, 56),   # sky
    "index":  (153, 211, 52),   # emerald
    "middle": (36, 191, 251),   # amber
    "ring":   (250, 139, 167),  # violet
    "pinky":  (133, 113, 251),  # rose
    "palm":   (238, 238, 238),  # white
}
FINGER_OF = {}
for i, name in enumerate(NAMES):
    FINGER_OF[i] = "palm" if i == 0 else name.split()[0].lower()
FINGER_OF[5], FINGER_OF[6], FINGER_OF[7], FINGER_OF[8] = "index", "index", "index", "index"
FINGER_OF[9], FINGER_OF[10], FINGER_OF[11], FINGER_OF[12] = "middle", "middle", "middle", "middle"
FINGER_OF[13], FINGER_OF[14], FINGER_OF[15], FINGER_OF[16] = "ring", "ring", "ring", "ring"
FINGER_OF[17], FINGER_OF[18], FINGER_OF[19], FINGER_OF[20] = "pinky", "pinky", "pinky", "pinky"


def detect_from_bytes(img_bytes):
    # JPEG/PNG bytes -> result dict (raw, normalized, features, stats) or None.
    arr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return None
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    start = time.perf_counter()
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    latency_ms = (time.perf_counter() - start) * 1000.0

    if not result.hand_landmarks:
        return None

    hand = result.hand_landmarks[0]
    raw = np.array([[lm.x, lm.y, lm.z] for lm in hand])            # (21, 3)
    coords = raw - raw[0]                                          # wrist -> origin
    scale = float(np.linalg.norm(coords[12]))                      # wrist -> middle tip
    if scale > 1e-6:
        coords = coords / scale

    top = result.handedness[0][0] if result.handedness and result.handedness[0] else None
    is_left = bool(top and "left" in top.category_name.lower())

    return {
        "handedness": "Left" if is_left else "Right",
        "confidence": float(top.score) if top else 0.0,
        "latency_ms": latency_ms,
        "scale": scale,
        "raw": raw,
        "normalized": coords,
        "features": coords.flatten(),
        "image_bgr": arr,
    }


def draw_overlay(bgr, raw):
    # Annotate the image with the color-coded skeleton + labels. Returns BGR image.
    h, w = bgr.shape[:2]
    out = bgr.copy()
    lw = max(2, w // 400)
    r = max(4, w // 130)

    for a, b in CONNECTIONS:
        pa, pb = raw[a], raw[b]
        color = FINGER_BGR[FINGER_OF[b] if FINGER_OF[b] != "palm" else FINGER_OF[a]]
        cv2.line(out, (int(pa[0]*w), int(pa[1]*h)), (int(pb[0]*w), int(pb[1]*h)),
                 color, lw, cv2.LINE_AA)

    # scale reference: wrist -> middle fingertip
    cv2.line(out, (int(raw[0][0]*w), int(raw[0][1]*h)),
             (int(raw[12][0]*w), int(raw[12][1]*h)), (255, 255, 255), 1, cv2.LINE_AA)

    for i, p in enumerate(raw):
        x, y = int(p[0]*w), int(p[1]*h)
        cv2.circle(out, (x, y), r, FINGER_BGR[FINGER_OF[i]], -1, cv2.LINE_AA)
        cv2.circle(out, (x, y), r, (10, 10, 10), max(1, r//4), cv2.LINE_AA)
        if w > 480:  # labels on big enough images
            cv2.putText(out, str(i), (x - 6, y - r - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.4, w/1400), (245, 245, 245), 1, cv2.LINE_AA)

    return out

print("Pipeline ready ✔")""")


code(r'''#@title 3 · HTML report builder (the "frontend", inside Colab)
CSS = """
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

FINGER_HEX = {"thumb": "#38bdf8", "index": "#34d399", "middle": "#fbbf24",
              "ring": "#a78bfa", "pinky": "#fb7185"}


def build_report_html(res, photo_b64):
    norm = res["normalized"]
    features = res["features"]
    conf = res["confidence"]
    lat = res["latency_ms"]

    img_html = f'<img src="data:image/png;base64,{photo_b64}" alt="hand with skeleton">'

    stats = f"""
      <div class="stat"><div class="k">Hand</div><div class="v">{res["handedness"]}</div>
        <div class="h">{conf:.0%} confident</div></div>
      <div class="stat"><div class="k">Confidence</div><div class="v">{conf:.0%}</div>
        <div class="h">detection score</div></div>
      <div class="stat"><div class="k">Latency</div><div class="v">{lat:.0f} ms</div>
        <div class="h">MediaPipe detect</div></div>
      <div class="stat"><div class="k">Scale unit</div><div class="v">{res["scale"]:.3f}</div>
        <div class="h">wrist → middle tip</div></div>"""

    vector_str = ", ".join(f"{v:.4f}" for v in features)

    joints = []
    for i in range(21):
        x, y, z = norm[i]
        joints.append(f"""
      <div class="joint"><div class="nm"><span class="idx">{i}</span>{NAMES[i]}</div>
        <div class="vals"><div class="x">X<br><b>{x:.4f}</b></div>
        <div class="y">Y<br><b>{y:.4f}</b></div><div class="z">Z<br><b>{z:.4f}</b></div></div></div>""")
    joints_html = "\n".join(joints)

    payload = {
        "handedness": res["handedness"],
        "confidence": round(conf, 4),
        "latency_ms": round(lat, 2),
        "scale": round(res["scale"], 6),
        "raw": [[round(float(v), 6) for v in row] for row in res["raw"]],
        "normalized": [[round(float(v), 6) for v in row] for row in norm],
        "features": [round(float(v), 6) for v in features],
    }
    json_str = json.dumps(payload, indent=2)
    json_escaped = json_str.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    legend = "".join(
        f'<span><i style="background:{c}"></i>{k}</span>' for k, c in FINGER_HEX.items())

    html = f"""
<style>{CSS}</style>
<div class="report">
  <div class="head">
    <span style="font-size:26px">✋</span>
    <div><h1>Hand Landmark Report</h1>
      <div class="sub">21 landmarks → 63 numbers · MediaPipe Hands · wrist origin, scale = 1</div></div>
    <span class="badge">● {res["handedness"]} · {conf:.0%}</span>
  </div>
  <div class="cols">
    {img_html}
    <div class="panel">
      <div class="grid2">{stats}</div>
      <div class="toolbar">
        <div class="t">Normalized feature vector <b>({len(features)})</b> — same vector a sign-classifier trains on</div>
        <button class="btn" onclick="copyVec()">⧉ Copy</button>
        <button class="btn ghost" onclick="dlJSON()">↓ Download JSON</button>
        <textarea id="vec" readonly spellcheck="false">{vector_str}</textarea>
      </div>
    </div>
  </div>
  <div class="legend">{legend}</div>
  <div style="font-size:13px;font-weight:600;margin-top:18px">Landmarks by joint</div>
  <div class="joints">{joints_html}</div>
  <div class="note">Detected {res["handedness"].lower()} hand · {lat:.0f} ms · scale {res["scale"]:.3f}.
    Re-run the capture cell for a new photo. JSON also saved to hand_landmarks.json.</div>
</div>
<pre id="json-data" style="display:none">{json_escaped}</pre>"""

    script = """
<script>
function copyVec() {
  var t = document.getElementById('vec');
  t.focus(); t.select(); t.setSelectionRange(0, 999999);
  var ok = false;
  try { ok = document.execCommand('copy'); } catch (e) {}
  if (!ok) {
    try { navigator.clipboard.writeText(t.value).then(function(){ flash(true); }); return; }
    catch (e2) {}
  }
  flash(ok);
}
function flash(ok) {
  var b = document.querySelector('.btn');
  var old = b.textContent;
  b.textContent = ok ? '✓ Copied' : 'Select + Ctrl/Cmd+C';
  setTimeout(function(){ b.textContent = old; }, 1400);
}
function dlJSON() {
  var pre = document.getElementById('json-data');
  var blob = new Blob([pre.textContent], {type: 'application/json'});
  var a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'hand_landmarks.json';
  document.body.appendChild(a); a.click();
  setTimeout(function(){ URL.revokeObjectURL(a.href); a.remove(); }, 400);
}
</script>
"""
    return html + script
''')  # noqa: E501


code(r'''#@title 4 · Capture helper — webcam with a photo-picker fallback
def capture_photo():
    # Buttons render immediately; the camera is only requested on click, so a
    # blocked camera (Safari/Firefox or denied Chrome permission) shows a clear
    # message instead of an empty cell. "📁 Choose a photo" always works.
    js = Javascript(r"""
        function capturePhoto() {
            return new Promise((resolve) => {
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

                let stream = null;
                btnCam.onclick = async () => {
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
                    try {
                        stream = await navigator.mediaDevices.getUserMedia({video: true});
                        video.srcObject = stream;
                        video.style.display = 'block';
                        await video.play();
                        btnCam.textContent = '📸 Capture frame';
                        errBox.style.display = 'none';
                    } catch (err) {
                        errBox.textContent = 'Camera unavailable (' + err.name + '). '
                            + "use the 'Choose a photo' button below — it always works.";
                        errBox.style.display = 'block';
                    }
                };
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
    display(js)
    data_url = eval_js('capturePhoto()')   # blocks until the user captures or picks a photo
    return base64.b64decode(data_url.split(',')[1])

print("Capture helper ready ✔")''')


code(r"""#@title 5 · CAPTURE & SHOW — run this to take a photo and see the report
try:
    img_bytes = capture_photo()   # webcam, or "Choose a photo" fallback
except Exception as e:
    print('Capture UI failed to start:', e)
    print('Tip: use the upload cell (next one), or check the browser camera')
    print('permission for colab.research.google.com (camera icon in the address bar).')
    raise

res = detect_from_bytes(img_bytes)
clear_output(wait=True)

if res is None:
    display(HTML('''
      <div style="font-family:system-ui;background:#1c1014;color:#fca5a5;border:1px solid #7f1d1d;
        border-radius:12px;padding:16px;max-width:520px;margin:10px 0;">
        <b>No hand detected</b> — make sure your hand is clearly in frame, with good
        lighting, palm facing the camera. Then re-run this cell.
      </div>'''))
else:
    annotated = draw_overlay(res["image_bgr"], res["raw"])
    ok, buf = cv2.imencode('.png', annotated)
    photo_b64 = base64.b64encode(buf.tobytes()).decode()
    display(HTML(build_report_html(res, photo_b64)))

    with open('hand_landmarks.json', 'w') as f:
        json.dump({
            "handedness": res["handedness"],
            "confidence": round(res["confidence"], 4),
            "scale": round(res["scale"], 6),
            "raw": [[round(float(v), 6) for v in row] for row in res["raw"]],
            "normalized": [[round(float(v), 6) for v in row] for row in res["normalized"]],
            "features": [round(float(v), 6) for v in res["features"]],
        }, f, indent=2)
    with open('photo.jpg', 'wb') as f:
        f.write(img_bytes)
    print("Saved: photo.jpg + hand_landmarks.json")""")


code(r"""#@title 6 · No camera? Upload an image instead
from google.colab import files

uploaded = files.upload()  # pick a hand photo from your computer
for name, data in uploaded.items():
    res = detect_from_bytes(data)
    clear_output(wait=True)
    if res is None:
        print(f'No hand detected in "{name}" — try another photo.')
    else:
        annotated = draw_overlay(res["image_bgr"], res["raw"])
        ok, buf = cv2.imencode('.png', annotated)
        display(HTML(build_report_html(res, base64.b64encode(buf.tobytes()).decode())))
        with open('hand_landmarks.json', 'w') as f:
            json.dump({
                "handedness": res["handedness"],
                "confidence": round(res["confidence"], 4),
                "scale": round(res["scale"], 6),
                "raw": [[round(float(v), 6) for v in row] for row in res["raw"]],
                "normalized": [[round(float(v), 6) for v in row] for row in res["normalized"]],
                "features": [round(float(v), 6) for v in res["features"]],
            }, f, indent=2)
        print(f'Saved hand_landmarks.json from "{name}"')""")


md(r"""## Troubleshooting: nothing shows up?

- **Buttons should appear immediately** when cell 5 runs. If you see buttons but the
  camera never starts, your browser blocks webcam access inside Colab's embedded frame:
  - **Chrome** — click the camera icon in the address bar and allow the camera for
    `colab.research.google.com`.
  - **Safari / Firefox** — they block the camera in Colab's sandboxed frame; just use
    **📁 Choose a photo** instead (or run Colab in Chrome).
  - Still stuck? Use the **upload cell** (cell 6) — it needs no camera at all.
- If cell 5 shows nothing at all, run cells 1 → 4 first, then 5, and check that cell 1
  printed "Setup complete ✔" without errors.
- Cell 5 intentionally waits for your click — it's not hung, just waiting.

## Notes

- **Re-run cell 5** to capture another photo — the report replaces itself.
- The **63 numbers** are the same normalized vector your sign-interpreter notebook trains on:
  wrist at origin, scaled so wrist → middle fingertip = 1.
- Outputs are also saved as files: `photo.jpg` and `hand_landmarks.json` (download them
  from the Colab Files panel).
- If the copy button doesn't work in your browser, select the text in the box and press
  Ctrl/Cmd+C.""")

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

if __name__ == "__main__":
    with open("Hand_Landmarks_in_Colab.ipynb", "w") as f:
        json.dump(NOTEBOOK, f, indent=1)
    print("Wrote Hand_Landmarks_in_Colab.ipynb with", len(CELLS), "cells")
