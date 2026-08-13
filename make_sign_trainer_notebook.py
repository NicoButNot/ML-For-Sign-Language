#!/usr/bin/env python3
"""Build Sign_Language_Trainer.ipynb from the current .py files.

Three cells, ready to upload to Colab:
  Cell 1  Setup          pip install + download hand_landmarker.task
  Cell 2  PART A (train) sign_trainer_train.py  (full menu)
  Cell 3  PART B (demo)  sign_trainer_demo.py   (live interpreter)

Run:  python3 make_sign_trainer_notebook.py
"""

import json

HERE = __file__ and __import__("os").path.dirname(__file__)


def read(name):
    with open(__import__("os").path.join(HERE, name)) as f:
        return f.read()


SETUP = r"""#@title 1 · Setup — install + download the MediaPipe model (run once)
# MediaPipe 1.x is the version that works cleanly on Colab: it accepts
# Colab's numpy 2 and protobuf 5 (older 0.10.x pins downgrade numpy +
# protobuf and break TensorFlow etc.), and it does NOT have the
# "audio_classifier is not defined" bug.
# If anything fails: Runtime → Restart session, then run this cell again.
import sys
for name in list(sys.modules):
    if name.startswith("mediapipe"):
        del sys.modules[name]   # drop leftover modules from a failed import

!pip uninstall -y mediapipe 2>/dev/null | tail -1
!pip install -q --no-cache-dir mediapipe==1.0.0 kagglehub
# middle-ground pins: satisfy BOTH the numpy>=2 crowd and numba (<2.1),
# and the protobuf>=5.26..<6 crowd — keeps pip's conflict list empty
!pip install -q numpy==2.0.2 protobuf==5.29.4
!wget -q -O hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

import mediapipe as mp
print("Setup complete ✔ — mediapipe", mp.__version__)
print("Next: run cell 2 (train), then cell 3 (demo).")"""


def code_cell(source, title=None):
    if title:
        source = f"#@title {title}\n" + source
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


CELLS = [
    {"cell_type": "markdown", "metadata": {}, "source": [
        "# 🤟 Sign Language Trainer — train & run, all inside Colab\n\n"
        "**Cell 1** sets things up (once per session). **Cell 2** shows a menu: "
        "record signs, train on a folder / Kaggle, tweak the network, and save "
        "the weights — both `asl_model.pkl` and `asl_model.pt` (PyTorch) get "
        "downloaded to your computer. **Cell 3** is the live interpreter that "
        "builds a sentence as you sign.\n\n"
        "Use the exported `asl_model.pt` with **`run_asl_model.py`** on your "
        "computer to run the model outside Colab."]},
    code_cell(SETUP),
    code_cell(read("sign_trainer_train.py"), "2 · PART A — TRAIN"),
    code_cell(read("sign_trainer_demo.py"), "3 · PART B — DEMO"),
]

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

OUT = __import__("os").path.join(HERE, "Sign_Language_Trainer.ipynb")
with open(OUT, "w") as f:
    json.dump(NOTEBOOK, f, indent=1)
print(f"Wrote {OUT} with {len(CELLS)} cells "
      f"({sum(len(c.get('source', [])) for c in CELLS)} lines)")
