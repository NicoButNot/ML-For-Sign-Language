#!/usr/bin/env python3
"""
run_trainer_locally.py — the Sign Language Trainer, running on your computer.
==============================================================================

This is the whole app: record signs from your webcam, train a small neural
network on the hand landmarks, export the weights, and interpret live. It
starts a tiny local web server and opens your browser — the browser is the
"screen" (menu, webcam capture, network-settings form, and the live
interpreter all render there), while training output prints in this terminal.

    # one time:
    python3 -m venv .venv && source .venv/bin/activate
    pip install torch mediapipe opencv-python joblib scikit-learn pandas matplotlib

    # every time:
    source .venv/bin/activate
    python run_trainer_locally.py

Then click through the menu in the browser. Folder paths get typed in THIS
terminal. Ctrl+C stops the server.

How it works: sign_trainer.py talks to the browser through a small
"bridge" API that mirrors what a Colab kernel provides (eval_js, files,
frame streaming), so the trainer logic stays in one place and runs here
without any Colab.
"""

import base64
import json
import os
import queue
import socket
import sys
import threading
import types
import webbrowser

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

# Keep matplotlib headless so the confusion-matrix plot never opens a
# blocking window — it must be set BEFORE the trainer imports matplotlib.
os.environ.setdefault("MPLBACKEND", "Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)          # model/data files land in this folder
TRAINER_FILE = os.path.join(HERE, "sign_trainer.py")

# ==============================================================
#  1. FAKE google.colab + IPython.display
#     (so the trainer's Colab-only imports work on a normal Python)
# ==============================================================


def _fake_module(name):
    mod = types.ModuleType(name)
    sys.modules.setdefault(name, mod)
    return mod


_ipython_fake = _fake_module("IPython")
_ipython_fake.get_ipython = lambda: None   # kagglehub checks for Colab via this
_fake_module("IPython.display")
_fake_module("google")
_fake_module("google.colab")
_fake_module("google.colab.output")
_fake_module("google.colab.files")

# ==============================================================
#  2. THE BRIDGE — a web page that acts like Colab's output panel
#     Tasks flow Python -> browser and back:
#       js       : run this JS, return its resolved value  (eval_js)
#       html     : append this HTML to the page           (display)
#       clear    : wipe the page output                   (clear_output)
#       upload   : ask the browser for a file             (files.upload)
#       download : trigger a browser download             (files.download)
# ==============================================================


class Bridge:
    def __init__(self):
        self.tasks = queue.Queue()      # FIFO, one consumer (the browser)
        self.results = {}               # task id -> threading.Event
        self.values = {}                # task id -> resolved payload
        self._lock = threading.Lock()
        self._id = 0
        self._frame_handler = None      # live interpreter: frame -> status HTML

    def new_id(self):
        with self._lock:
            self._id += 1
            return str(self._id)

    def _submit(self, task, wait=False):
        task_id = self.new_id()
        task["id"] = task_id
        ev = None
        if wait:   # only the calls that need the answer create an event
            ev = threading.Event()
            with self._lock:
                self.results[task_id] = ev
        self.tasks.put(task)
        return task_id, ev

    def _wait(self, ev, task_id):
        ev.wait()   # blocks until the browser answers (like Colab's eval_js)
        with self._lock:
            val = self.values.pop(task_id, None)
            self.results.pop(task_id, None)
        return val

    # ---- the APIs the trainer calls ----
    def eval_js(self, code):
        task_id, ev = self._submit({"type": "js", "code": code}, wait=True)
        raw = self._wait(ev, task_id)
        if raw is None:
            raise RuntimeError("The browser tab was closed while waiting.")
        try:
            return json.loads(raw)
        except Exception:
            return raw

    def display_html(self, html):
        self._submit({"type": "html", "html": html})   # fire and forget

    def display_js(self, code):
        self._submit({"type": "js", "code": code})     # define the function

    def clear(self):
        self._submit({"type": "clear"})

    def upload(self):
        task_id, ev = self._submit({"type": "upload"}, wait=True)
        raw = self._wait(ev, task_id)      # {"name": ..., "bytes": ...}
        if not raw or not raw.get("bytes"):
            return {}
        return {raw["name"]: raw["bytes"]}

    def download(self, name):
        if not os.path.exists(name):
            print(f"(download skipped — {name} doesn't exist)")
            return
        os.makedirs("downloads", exist_ok=True)
        dst = os.path.join("downloads", name)
        with open(name, "rb") as f:
            data = f.read()
        with open(dst, "wb") as f:
            f.write(data)
        print(f"Saved a copy to {os.path.abspath(dst)}")
        data_url = ("data:application/octet-stream;base64,"
                    + base64.b64encode(data).decode())
        self._submit({"type": "download", "name": name, "dataUrl": data_url})

    def set_frame_handler(self, handler):
        """The live interpreter registers a callable here: it receives
        each frame's payload (data URL or 'action:undo'/'action:clear')
        and returns the status HTML fragment for the browser to show.
        Runs on the HTTP server's thread (one call per browser frame)."""
        self._frame_handler = handler

    # ---- HTTP side ----
    def handle_next(self):
        try:
            return self.tasks.get_nowait()
        except queue.Empty:
            return {"none": True}

    def handle_result(self, task_id, payload):
        with self._lock:
            ev = self.results.get(task_id)
            if ev is not None:
                self.values[task_id] = payload
                ev.set()


BRIDGE = Bridge()

# ---- hook the fake modules up to the bridge ----
_ipython_display = sys.modules["IPython.display"]


def _html(s):
    return ("html", s)


def _js(s):
    return ("js", s)


def _clear_output(wait=False):
    BRIDGE.clear()


def _display(obj):
    if isinstance(obj, tuple) and obj and obj[0] in ("html", "js"):
        tag, payload = obj
        if tag == "html":
            BRIDGE.display_html(payload)
        else:
            BRIDGE.display_js(payload)
    else:
        print(obj)


_ipython_display.HTML = _html
_ipython_display.Javascript = _js
_ipython_display.clear_output = _clear_output
_ipython_display.display = _display

sys.modules["google.colab.output"].eval_js = BRIDGE.eval_js
sys.modules["google.colab.output"].register_frame_handler = BRIDGE.set_frame_handler
sys.modules["google.colab.files"].upload = BRIDGE.upload
sys.modules["google.colab.files"].download = BRIDGE.download

# ==============================================================
#  3. THE WEB PAGE + BRIDGE JAVASCRIPT
# ==============================================================

PAGE_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign Language Trainer</title>
<style>
  :root{
    --bg:#f7f7f6; --surface:#ffffff; --surface-2:#fafaf9;
    --border:#e7e5e4; --border-strong:#d6d3d1;
    --text:#1c1917; --text-2:#78716c; --text-3:#a8a29e;
    --accent:#059669; --accent-hover:#047857;
    --accent-soft:#ecfdf5; --accent-border:#a7f3d0;
    --danger:#dc2626; --danger-soft:#fef2f2;
    --success:#16a34a; --success-soft:#f0fdf4;
    --radius:12px; --radius-sm:8px;
    --shadow-sm:0 1px 2px rgba(0,0,0,.05);
    --shadow:0 1px 2px rgba(0,0,0,.04),0 10px 28px rgba(0,0,0,.07);
    --font:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Inter,Helvetica,Arial,sans-serif;
    --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  }
  @media (prefers-color-scheme:dark){
    :root{
      --bg:#0c0c0e; --surface:#17171a; --surface-2:#1c1c1f;
      --border:#26262b; --border-strong:#3f3f46;
      --text:#f4f4f5; --text-2:#a1a1aa; --text-3:#71717a;
      --accent:#34d399; --accent-hover:#6ee7b7;
      --accent-soft:rgba(52,211,153,.12); --accent-border:rgba(52,211,153,.35);
      --danger:#f87171; --danger-soft:rgba(248,113,113,.12);
      --success:#4ade80; --success-soft:rgba(74,222,128,.12);
      --shadow:0 1px 2px rgba(0,0,0,.4),0 12px 32px rgba(0,0,0,.5);
    }
  }
  *{box-sizing:border-box;}
  body{ background:var(--bg); color:var(--text); font-family:var(--font);
        margin:0; min-height:100vh; -webkit-font-smoothing:antialiased; }
  .shell{ max-width:760px; margin:0 auto; padding:34px 20px 72px; }
  .shell header{ display:flex; align-items:center; gap:12px; margin-bottom:24px; }
  .shell header .logo{ width:36px; height:36px; border-radius:9px; flex-shrink:0;
      background:var(--accent); color:#fff; display:grid; place-items:center; }
  .shell header .logo svg{ width:19px; height:19px; }
  .shell header .name{ font-size:15px; font-weight:700; letter-spacing:-.01em; }
  .shell header .tag{ font-size:12.5px; color:var(--text-2); margin-top:2px; }
  .shell footer{ margin-top:40px; padding-top:16px; border-top:1px solid var(--border);
      font-size:12px; color:var(--text-3); }
</style>
</head>
<body>
  <div class="shell">
    <header>
      <div class="logo">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"
             stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 12h4l2-7 4 14 2-7h6"/>
        </svg>
      </div>
      <div>
        <div class="name">Sign Language Trainer</div>
        <div class="tag">Train &middot; Export &middot; Interpret &mdash; all on your machine</div>
      </div>
    </header>
    <div id="out"></div>
    <footer>Output appears above &middot; training progress prints in the terminal.</footer>
  </div>
  <script src="/bridge.js"></script>
</body>
</html>
"""

BRIDGE_JS = r"""
(function () {
  const out = document.getElementById('out');
  const api = '/api';

  function postJSON(url, data) {
    return fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }).then(r => r.json());
  }

  function pickFile(accept) {
    return new Promise((resolve) => {
      const input = document.createElement('input');
      input.type = 'file';
      input.accept = accept || '*/*';
      input.style.display = 'none';
      input.onchange = () => {
        const f = input.files[0];
        if (!f) { resolve(null); return; }
        const reader = new FileReader();
        reader.onload = () => resolve({ dataUrl: reader.result, name: f.name });
        reader.readAsDataURL(f);
      };
      document.body.appendChild(input);
      input.click();
    });
  }

  async function runTask(task) {
    if (task.type === 'js') {
      let value;
      try {
        // INDIRECT eval: runs in global scope, so function definitions
        // (mainMenu, captureUI, ...) persist across tasks.
        value = await Promise.resolve((0, eval)(task.code));
      } catch (e) {
        value = { __error__: String(e && (e.stack || e)) };
      }
      await postJSON(api + '/result?id=' + task.id,
                     { value: JSON.stringify(value) });
    } else if (task.type === 'html') {
      const el = document.createElement('div');
      el.className = 'ui';
      el.innerHTML = task.html;
      out.appendChild(el);
      window.scrollTo(0, document.body.scrollHeight);
      await postJSON(api + '/result?id=' + task.id, {});
    } else if (task.type === 'clear') {
      out.innerHTML = '';
      await postJSON(api + '/result?id=' + task.id, {});
    } else if (task.type === 'upload') {
      const file = await pickFile(task.accept || '.zip,.jpg,.png,.jpeg');
      if (file) {
        // send the raw bytes (leaner than base64 for big zips)
        const bytes = await fetch(file.dataUrl).then(r => r.arrayBuffer());
        await fetch(api + '/result?id=' + task.id + '&upload=1', {
          method: 'POST',
          headers: { 'X-Filename': encodeURIComponent(file.name) },
          body: bytes,
        });
      } else {
        await postJSON(api + '/result?id=' + task.id, {});
      }
    } else if (task.type === 'download') {
      const a = document.createElement('a');
      a.href = task.dataUrl;
      a.download = task.name;
      document.body.appendChild(a);
      a.click();
      a.remove();
      await postJSON(api + '/result?id=' + task.id, {});
    }
  }

  async function loop() {
    try {
      const r = await fetch(api + '/next');
      const task = await r.json();
      if (task && task.id) await runTask(task);
    } catch (e) { /* server hiccup — just retry */ }
    setTimeout(loop, 60);
  }

  // the capture UI calls this in Colab; harmless stub here
  window.google = { colab: { output: { setIframeHeight: function () {} } } };

  loop();
})();
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):     # keep the console quiet
        pass

    def _bytes(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._bytes(PAGE_HTML.encode(), "text/html; charset=utf-8")
        elif path == "/bridge.js":
            self._bytes(BRIDGE_JS.encode(), "application/javascript")
        elif path == "/api/next":
            self._json(BRIDGE.handle_next())
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/frame":
            # Live interpreter: browser streams webcam frames here.
            length = int(self.headers.get("Content-Length", 0) or 0)
            body = self.rfile.read(length) if length else b""
            try:
                payload = json.loads(
                    body.decode("utf-8", "replace")).get("payload")
            except Exception:
                payload = None
            handler = BRIDGE._frame_handler
            if handler is None:
                self._json({"html": "<div class='t'>Live interpreter "
                                     "is not running.</div>"})
                return
            try:
                html = handler(payload)
            except Exception as error:   # never kill the stream on one bad frame
                html = ("<div class='t' style='color:#fca5a5'>Frame error: "
                        + str(error) + "</div>")
            self._json({"html": html})
            return
        if path != "/api/result":
            self._json({"error": "not found"}, 404)
            return
        qs = parse_qs(urlparse(self.path).query)
        task_id = qs.get("id", [""])[0]
        length = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(length) if length else b""
        if qs.get("upload", ["0"])[0] == "1":
            # raw file bytes with the filename in a header
            name = unquote(self.headers.get("X-Filename", "upload.bin"))
            BRIDGE.handle_result(task_id, {"name": name, "bytes": body})
        else:
            # the browser posts {"value": <json string of the JS result>}
            try:
                payload = json.loads(
                    body.decode("utf-8", "replace")).get("value")
            except Exception:
                payload = None
            BRIDGE.handle_result(task_id, payload)
        self._json({"ok": True})


# ==============================================================
#  4. LOAD THE TRAINER (sign_trainer.py, unchanged)
# ==============================================================

def terminal_input(prompt=""):
    print(prompt, end="", flush=True)
    return sys.stdin.readline().strip()


def folder_input(prompt=""):
    """Local replacement for the trainer's folder prompt.

    The folder is already on this computer, so pressing Enter (which
    would trigger the browser ZIP upload) makes no sense — we just ask
    for the folder path and keep asking until we get one.
    """
    if "folder's path" not in prompt:
        return terminal_input(prompt)
    print()
    print("Locally the folder is on this computer — no upload needed.")
    print("   Just type the FULL path to the folder (one subfolder per sign):")
    print("   e.g. /Users/you/Downloads/asl_combined_sample")
    while True:
        path = terminal_input("Folder path: ").strip()
        if path:
            return path
        print("   (empty isn't a folder locally — type the path, or Ctrl+C to cancel)")


def load_trainer():
    src = open(TRAINER_FILE).read().splitlines()
    cut = next(i for i, line in enumerate(src)
               if line.startswith("# --- Run the menu and dispatch ---"))
    code = "\n".join(src[:cut])

    ns = {"__name__": "sign_trainer_local",
          "input": folder_input}        # folder paths get typed here
    exec(compile(code, TRAINER_FILE, "exec"), ns)
    return ns


def run_menu(ns):
    actions = {
        "record": "record_signs",
        "train_mine": "train_my_signs",
        "train_folder": "train_my_folder",
        "train_kaggle": "train_kaggle_asl",
        "settings": "network_settings",
        "download": "download_model",
        "export_pt": "export_torch_model",
        "live": "interpreter",
    }
    while True:
        choice = ns["main_menu"]()
        if choice == "quit":
            return
        fn = actions.get(choice)
        if fn is None:
            print("Unknown menu choice:", choice)
            continue
        ns[fn]()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def main():
    port = free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"

    print("=" * 62)
    print("SIGN LANGUAGE TRAINER — running locally")
    print(f"    Open your browser:  {url}")
    print("    (opening it for you now...)")
    print("    - menu buttons / webcam / forms live in the browser")
    print("    - training output prints in THIS terminal")
    print("    - type folder paths in this terminal when asked")
    print("    - Ctrl+C quits")
    print("=" * 62)
    webbrowser.open(url)

    try:
        ns = load_trainer()   # builds the MediaPipe landmarker (a few seconds)
        run_menu(ns)
    except KeyboardInterrupt:
        print("\nBye!")
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
