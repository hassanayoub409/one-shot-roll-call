"""Shared pieces of the Streamlit app: model loading, cached photo analysis, settings and styling."""
import base64
import io
import json
from dataclasses import dataclass

import numpy as np
import streamlit as st
from PIL import Image

from rollcall import faces as fx
from rollcall.draw import AMBER, GREEN, RED, YELLOW, thumbnail
from rollcall.facenet import embed, load_facenet
from rollcall.matching import Roster
from rollcall.models import ensure_models, missing
from rollcall.paths import CALIBRATION_PATH, DEMO_DIR, FACENET_PATH

# Used only until models/calibration.json exists (scripts/calibrate_lfw.py).
PROVISIONAL = {"pipeline": {"margin": 0.2, "rotate": True, "preprocess": "prewhiten"},
               "presets": {"Strict": 0.85, "Balanced": 1.0, "Lenient": 1.1}}
PRESET_HELP = {
    "Strict": "Fewest strangers accepted (about 1 in 1,000 on LFW). Best for exam ID checks.",
    "Balanced": "The threshold with the highest accuracy on LFW. Good for attendance.",
    "Lenient": "Fewest genuine people missed, at the cost of more false matches (about 1 in 20 on LFW).",
}
STATUS_TEXT = {"match": "Recognized", "check": "Recognized, please double-check", "unknown": "Not on the roster"}


# ------------------------------------------------------------------ resources
@st.cache_resource(show_spinner=False)
def load_model():
    return load_facenet(FACENET_PATH)


@st.cache_data(show_spinner=False)
def load_calibration():
    return json.loads(CALIBRATION_PATH.read_text()) if CALIBRATION_PATH.exists() else None


@st.cache_data(show_spinner=False)
def load_demo():
    path = DEMO_DIR / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else None


def prepare_models():
    """Downloads the model weights on first run (about 90 MB), with a progress bar."""
    if not missing():
        return
    bar = st.progress(0.0, text="Downloading the pretrained FaceNet weights (first run only, about 90 MB)...")
    try:
        ensure_models(lambda f, name: bar.progress(f, text=f"Downloading {name}: {f:.0%}"))
    except Exception as e:  # network problems should be explained, not shown as a traceback
        st.error(f"Could not download the model files: {e}. Run `python scripts/download_models.py` and retry.")
        st.stop()
    bar.empty()


def pipeline():
    cal = load_calibration()
    return (cal or PROVISIONAL)["pipeline"]


def presets():
    cal = load_calibration()
    if not cal:
        return PROVISIONAL["presets"]
    ops = cal["variants"][cal["pipeline"]["variant"]]["operating_points"]
    values = {"Strict": ops["strict"]["threshold"], "Balanced": cal["threshold"], "Lenient": ops["lenient"]["threshold"]}
    return {k: round(v, 2) for k, v in values.items()}  # the same 0.01 steps as the threshold sliders


# ------------------------------------------------------------------ state
def roster() -> Roster:
    if "roster" not in st.session_state:
        st.session_state.roster = Roster()
    return st.session_state.roster


def threshold():
    return st.session_state.get("threshold", presets()["Balanced"])


def pretty_name(name):
    return " ".join(w[:1].upper() + w[1:] for w in name.replace("_", " ").split())


# ------------------------------------------------------------------ photo analysis
@dataclass
class Analysis:
    rgb: np.ndarray
    faces: list
    encodings: np.ndarray


@st.cache_data(show_spinner=False, max_entries=64)
def analyze(data: bytes, margin: float, rotate: bool, preprocess: str, max_side: int = 3000):
    """Finds and encodes every face in a photo. Cached on the photo's bytes, so reruns are instant."""
    rgb = fx.load_rgb(io.BytesIO(data), max_side=max_side)
    found = fx.find_faces(rgb, margin=margin, rotate=rotate)
    enc = embed(load_model(), np.stack([f.crop for f in found]), mode=preprocess) if found else np.zeros((0, 128))
    return Analysis(rgb, found, enc)


def analyze_photo(data: bytes):
    p = pipeline()
    return analyze(data, p["margin"], p["rotate"], p["preprocess"])


def face_of(data: bytes):
    """The largest face in a photo (the person posing) and its encoding, plus how many faces were seen."""
    a = analyze_photo(data)
    if not a.faces:
        return None, None, 0, a
    i = int(np.argmax([f.box[2] * f.box[3] for f in a.faces]))
    return a.faces[i], a.encodings[i], len(a.faces), a


def quality_notes(face, n_faces):
    notes = []
    if n_faces > 1:
        notes.append(f"{n_faces} faces in the picture: the largest one is used.")
    if face.size < 60:
        notes.append(f"The face is small ({face.size} px wide). Faces under about 60 px lose detail; move closer.")
    if face.sharpness < 40:
        notes.append("The face looks blurry. A sharper photo gives a more reliable encoding.")
    return notes


def demo_truth(faces, demo):
    """Who each detected face in the demo class photo really is, from the tile its centre falls in.

    The largest face in a tile is that tile's person; any other face in it (someone in the background of the
    original picture) is "background", and faces outside every tile are None.
    """
    tiles = []
    for f in faces:
        cx, cy = f.box[0] + f.box[2] / 2, f.box[1] + f.box[3] / 2
        tiles.append(next((k for k, p in enumerate(demo["group_photo"]["people"])
                           if p["box"][0] <= cx <= p["box"][0] + p["box"][2]
                           and p["box"][1] <= cy <= p["box"][1] + p["box"][3]), None))
    out = []
    for i, (f, k) in enumerate(zip(faces, tiles)):
        if k is None:
            out.append(None)
            continue
        biggest = max((j for j, t in enumerate(tiles) if t == k), key=lambda j: faces[j].box[2] * faces[j].box[3])
        out.append(demo["group_photo"]["people"][k]["name"] if i == biggest else "background")
    return out


def file_bytes(path):
    return path.read_bytes()


def data_uri(rgb, size=96):
    buf = io.BytesIO()
    Image.fromarray(thumbnail(rgb, size)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------ look and feel
CSS = f"""
<style>
.block-container {{padding-top: 2.2rem; max-width: 1200px;}}
.rc-hero {{background: linear-gradient(120deg, {GREEN} 0%, #3c6125 100%); color: white; border-radius: 18px;
          padding: 1.4rem 1.6rem; margin-bottom: 1.2rem;}}
.rc-hero h1 {{color: white; font-size: 1.9rem; margin: 0 0 .3rem 0; padding: 0;}}
.rc-hero p {{margin: 0; opacity: .95; font-size: 1.02rem;}}
.rc-hero .rc-chip {{display: inline-block; background: {YELLOW}; color: #2b2b2b; border-radius: 999px;
          padding: .1rem .7rem; font-size: .8rem; font-weight: 600; margin-bottom: .5rem;}}
.rc-card {{border-radius: 14px; padding: 1rem 1.1rem; border: 1px solid rgba(79,125,50,.25);
          background: rgba(255,209,106,.10); height: 100%;}}
.rc-verdict {{border-radius: 16px; padding: 1.1rem 1.3rem; color: white; margin-bottom: .8rem;}}
.rc-verdict h2 {{color: white; margin: 0; padding: 0; font-size: 1.6rem;}}
.rc-verdict p {{margin: .25rem 0 0 0;}}
.rc-ok {{background: {GREEN};}} .rc-warn {{background: {AMBER}; color: #2b2b2b;}} .rc-warn h2 {{color: #2b2b2b;}}
.rc-bad {{background: {RED};}}
.rc-step {{text-align: center; border-radius: 14px; padding: .8rem .5rem; background: rgba(255,209,106,.18);
          border: 1px solid rgba(245,181,46,.5); height: 100%;}}
.rc-step b {{display: block; color: {GREEN}; font-size: 1.02rem; margin-bottom: .2rem;}}
.rc-step span {{font-size: .85rem;}}
.rc-legend span {{display: inline-block; margin-right: 1.1rem; font-size: .9rem;}}
.rc-dot {{display: inline-block; width: .8rem; height: .8rem; border-radius: 3px; margin-right: .35rem;
         vertical-align: -1px;}}
.rc-name {{font-weight: 600; text-align: center; margin-top: .2rem; font-size: .92rem;}}
.rc-sub {{text-align: center; font-size: .8rem; opacity: .75;}}
</style>
"""


def style():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, text, chip=None):
    chip_html = f'<div class="rc-chip">{chip}</div>' if chip else ""
    st.markdown(f'<div class="rc-hero">{chip_html}<h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def verdict(kind, title, text):
    st.markdown(f'<div class="rc-verdict rc-{kind}"><h2>{title}</h2><p>{text}</p></div>', unsafe_allow_html=True)


def legend():
    items = [(GREEN, "Recognized"), (AMBER, "Recognized, close to the threshold"), (RED, "Not on the roster")]
    html = "".join(f'<span><i class="rc-dot" style="background:{c}"></i>{t}</span>' for c, t in items)
    st.markdown(f'<div class="rc-legend">{html}</div>', unsafe_allow_html=True)


def needs_demo():
    st.info("The demo class has not been built yet. Run `notebooks/prepare_on_colab.ipynb` (or "
            "`python scripts/build_demo.py`) and copy the `demo` folder into `assets/`.", icon=":material/info:")
