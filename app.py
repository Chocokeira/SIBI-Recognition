"""SIBI Alphabet Recognition - Streamlit application.

Run:  python -m streamlit run app.py

Tabs: Camera Recognition (snapshot) | Upload Image | Model Performance | SIBI Alphabet Guide
All numbers shown in "Model Performance" are read from files produced by
SIBI_CNN.ipynb (results/metrics.json, results/training_history.csv, ...).
Nothing is hard-coded.
"""

from __future__ import annotations

import html
import json
import threading
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from utils.preprocessing import (MODELS_DIR, PROJECT_ROOT, RESULTS_DIR, HandDetector, draw_bbox,
                                 extract_hand_roi, load_config, load_image_rgb)
from utils.prediction import ModelConsistencyError, SIBIPredictor

ASSETS_DIR = PROJECT_ROOT / "assets" / "alphabet"
LETTERS = [chr(c) for c in range(65, 91)]

# Palette (same as the presentation deck)
TEAL_DARK, TEAL, AMBER, RUST = "#0F3D3E", "#0F766E", "#F2A541", "#C2410C"

st.set_page_config(page_title="SIBI Alphabet Recognition", page_icon="✋", layout="wide")

st.markdown(
    f"""
    <style>
      /* ---------- page ---------- */
      .block-container {{padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1180px;}}
      #MainMenu, footer {{visibility: hidden;}}
      .hero [data-testid="stHeaderActionElements"], .hero h1 a {{display: none;}}
      h1, h2, h3 {{letter-spacing: -0.3px;}}

      /* ---------- hero ---------- */
      .hero {{background: {TEAL_DARK}; border-radius: 18px; padding: 1.8rem 2rem; color: #fff;
              display: flex; align-items: center; gap: 1.4rem; margin-bottom: 1.4rem;}}
      .hero-icon {{width: 64px; height: 64px; border-radius: 50%; background: {TEAL};
                   display: flex; align-items: center; justify-content: center; font-size: 32px; flex-shrink: 0;}}
      .hero h1 {{color: #fff; font-size: 2rem; margin: 0; padding: 0; font-weight: 700;}}
      .hero p {{color: #CFE3E0; margin: .35rem 0 .8rem 0; font-size: 1.02rem;}}
      .chip {{display: inline-block; background: rgba(255,255,255,.12); color: #fff; border-radius: 999px;
              padding: .22rem .75rem; margin: 0 .4rem .3rem 0; font-size: .85rem;}}
      .chip b {{color: {AMBER}; font-weight: 600;}}

      /* ---------- tabs as pills ---------- */
      .stTabs [data-baseweb="tab-list"] {{gap: .4rem; border-bottom: none; margin-bottom: .6rem;}}
      .stTabs [data-baseweb="tab"] {{background: #EEF4F3; border-radius: 999px; padding: .45rem 1.1rem;
                                     height: auto; color: {TEAL_DARK}; font-weight: 600;}}
      .stTabs [aria-selected="true"] {{background: {TEAL}; color: #fff;}}
      .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{display: none;}}

      /* ---------- cards ---------- */
      .card {{background: #fff; border: 1px solid #E2ECEA; border-radius: 16px; padding: 1.1rem 1.25rem;
              box-shadow: 0 2px 10px rgba(15,61,62,.06); margin-bottom: .9rem;}}
      .card-title {{font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; color: #5B8C85;
                    font-weight: 700; margin-bottom: .5rem;}}
      .info {{background: #EEF4F3; border-radius: 14px; padding: .85rem 1.1rem; color: {TEAL_DARK};
              font-size: .95rem; margin-bottom: 1rem;}}

      /* ---------- prediction ---------- */
      .pred-letter {{font-size: 5.2rem; font-weight: 800; line-height: 1; color: {TEAL};}}
      .pred-none {{font-size: 1.5rem; font-weight: 700; color: {RUST}; line-height: 1.3;}}
      .badge {{display: inline-block; border-radius: 999px; padding: .2rem .7rem; font-size: .8rem; font-weight: 700;}}
      .badge-ok {{background: #DDF1EE; color: {TEAL};}}
      .badge-warn {{background: #FDEBD3; color: #9A5B00;}}
      .badge-bad {{background: #F9DCD3; color: {RUST};}}
      .bar-row {{display: flex; align-items: center; gap: .6rem; margin: .35rem 0;}}
      .bar-label {{width: 1.6rem; font-weight: 700; color: {TEAL_DARK};}}
      .bar-track {{flex: 1; height: 12px; background: #EEF4F3; border-radius: 999px; overflow: hidden;}}
      .bar-fill {{height: 100%; border-radius: 999px;}}
      .bar-val {{width: 4.2rem; text-align: right; font-size: .9rem; color: #334155;}}
      .muted {{color: #6B7785; font-size: .88rem;}}

      /* ---------- metric tiles ---------- */
      .tile {{background: #fff; border: 1px solid #E2ECEA; border-radius: 16px; padding: 1rem 1.2rem;
              box-shadow: 0 2px 10px rgba(15,61,62,.06); height: 100%;}}
      .tile-val {{font-size: 2rem; font-weight: 800; color: {TEAL}; line-height: 1.1;}}
      .tile-lbl {{font-size: .85rem; color: #5B6B73; margin-top: .25rem;}}

      /* ---------- images, guide ---------- */
      [data-testid="stImage"] img {{border-radius: 12px;}}
      .letter-cap {{text-align: center; font-weight: 800; font-size: 1.25rem; color: {TEAL_DARK}; margin: -.2rem 0 .8rem 0;}}

      /* ---------- sidebar ---------- */
      [data-testid="stSidebar"] {{background: #F4F8F7;}}
      .side-row {{display: flex; justify-content: space-between; padding: .38rem 0;
                  border-bottom: 1px solid #E2ECEA; font-size: .9rem;}}
      .side-row span:first-child {{color: #5B6B73;}}
      .side-row span:last-child {{font-weight: 600; color: {TEAL_DARK}; text-align: right;}}
    </style>
    """,
    unsafe_allow_html=True,
)


# ======================================================================
# Cached resources
# ======================================================================

@st.cache_resource(show_spinner="Loading model ...")
def get_predictor():
    config = load_config()
    try:
        return SIBIPredictor.from_project(config), None
    except (FileNotFoundError, ModelConsistencyError, RuntimeError, ImportError) as exc:
        return None, str(exc)


@st.cache_resource(show_spinner=False)
def get_detector():
    config = load_config()
    try:
        return HandDetector(MODELS_DIR / config["hand_landmarker_filename"], "image", config), threading.Lock(), None
    except (FileNotFoundError, ImportError, RuntimeError) as exc:
        return None, threading.Lock(), str(exc)


@st.cache_data(show_spinner=False)
def read_json(path: str):
    p = Path(path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def read_csv(path: str):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


CONFIG = load_config()
predictor, model_error = get_predictor()
detector, detector_lock, detector_error = get_detector()
metrics = read_json(str(RESULTS_DIR / "metrics.json"))
threshold = predictor.threshold if predictor else float(CONFIG.get("confidence_threshold", 0.70))
n_classes = len(predictor.class_names) if predictor else CONFIG.get("num_classes")


def tile(value, label):
    st.markdown(f"<div class='tile'><div class='tile-val'>{html.escape(str(value))}</div>"
                f"<div class='tile-lbl'>{html.escape(label)}</div></div>", unsafe_allow_html=True)


# ======================================================================
# Shared analysis + rendering
# ======================================================================

def analyze_and_show(image_source, source_name: str):
    try:
        image_rgb = load_image_rgb(image_source)
    except ValueError as exc:
        st.error(f"Invalid image: {exc}")
        return
    if min(image_rgb.shape[:2]) < 32:
        st.error("Image is too small (minimum 32 x 32 pixels).")
        return

    if detector is None:
        st.warning(f"Hand detector unavailable ({detector_error}). The whole image is used.")
        result = extract_hand_roi(image_rgb, None, CONFIG, allow_fallback=True, force_full_image=True)
    else:
        with detector_lock:  # MediaPipe landmarker is not thread-safe
            result = extract_hand_roi(image_rgb, detector, CONFIG, allow_fallback=True)

    col_img, col_roi, col_pred = st.columns([1.35, 0.8, 1.15], gap="medium")
    with col_img:
        st.markdown(f"<div class='card-title'>{html.escape(source_name)}</div>", unsafe_allow_html=True)
        shown = draw_bbox(image_rgb, result.bbox, "hand", color=(15, 118, 110)) if result.status == "hand" else image_rgb
        st.image(shown)
    with col_roi:
        st.markdown("<div class='card-title'>Model input (ROI)</div>", unsafe_allow_html=True)
        st.image(cv2.resize(result.roi, (256, 256), interpolation=cv2.INTER_NEAREST))
        if result.status == "hand":
            st.markdown("<span class='badge badge-ok'>Hand detected</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='badge badge-warn'>No hand detected</span>"
                        "<div class='muted' style='margin-top:.4rem'>The whole image was used; "
                        "the prediction may be unreliable.</div>", unsafe_allow_html=True)
    with col_pred:
        st.markdown("<div class='card-title'>Recognition result</div>", unsafe_allow_html=True)
        if predictor is None:
            st.warning("Model not available. Train the model with SIBI_CNN.ipynb and copy the files "
                       f"into `models/`.\n\nDetails: {model_error}")
            return
        pred = predictor.predict(result.model_input, k=3)
        if pred.accepted:
            badge = ("<span class='badge badge-ok'>Recognized</span>" if result.status == "hand"
                     else "<span class='badge badge-warn'>Recognized (no hand detected)</span>")
            head = f"<div class='pred-letter'>{pred.label}</div>"
        else:
            badge = "<span class='badge badge-bad'>Low confidence</span>"
            head = (f"<div class='pred-none'>Unrecognized Gesture</div>"
                    f"<div class='muted'>Best guess: <b>{pred.best_label}</b> · below the "
                    f"{threshold:.0%} threshold</div>")
        bars = ""
        for i, (letter, prob) in enumerate(pred.top_k):
            color = TEAL if i == 0 and pred.accepted else ("#94A3B8" if i else AMBER)
            bars += (f"<div class='bar-row'><div class='bar-label'>{letter}</div>"
                     f"<div class='bar-track'><div class='bar-fill' style='width:{prob * 100:.1f}%;"
                     f"background:{color}'></div></div><div class='bar-val'>{prob * 100:.2f}%</div></div>")
        st.markdown(
            f"<div class='card'>{badge}<div style='margin:.7rem 0 .4rem 0'>{head}</div>"
            f"<div class='muted'>Confidence</div><div style='font-size:1.6rem;font-weight:800;color:#0F3D3E'>"
            f"{pred.confidence * 100:.2f}%</div></div>"
            f"<div class='card'><div class='card-title'>Top 3 predictions</div>{bars}</div>",
            unsafe_allow_html=True)


# ======================================================================
# Sidebar
# ======================================================================

with st.sidebar:
    st.markdown("### Model information")
    rows = [
        ("Model", CONFIG.get("model_filename")),
        ("Dataset", CONFIG.get("dataset_version") or "not trained yet"),
        ("Architecture", "Custom CNN"),
        ("Classes", f"{n_classes} (A–Z)"),
        ("Input size", f"{CONFIG['img_size']}×{CONFIG['img_size']}×{CONFIG['channels']}"),
        ("Threshold", f"{threshold:.2f}"),
    ]
    st.markdown("".join(f"<div class='side-row'><span>{k}</span><span>{html.escape(str(v))}</span></div>"
                        for k, v in rows), unsafe_allow_html=True)
    st.write("")
    if predictor is None:
        st.error("Trained model not found.")
    else:
        st.success("Model loaded")
    if detector is None:
        st.warning("Hand Landmarker not found.")
    st.markdown("<div class='muted' style='margin-top:1rem'>4 × (Conv2D → BatchNorm → MaxPool), "
                "GlobalAveragePooling, Dense 256, Dropout 0.5, Softmax.<br><br>"
                "Continuous real-time recognition: <code>python sibi_camera_recognition.py</code></div>",
                unsafe_allow_html=True)


# ======================================================================
# Hero + tabs
# ======================================================================

val_acc = f"{metrics['validation_accuracy'] * 100:.1f}%" if metrics else "—"
st.markdown(
    f"""
    <div class="hero">
      <div class="hero-icon">✋</div>
      <div>
        <h1>SIBI Alphabet Recognition</h1>
        <p>Sistem Isyarat Bahasa Indonesia Alphabet Recognition Using Convolutional Neural Network</p>
        <span class="chip">Classes <b>{n_classes}</b></span>
        <span class="chip">Dataset <b>{html.escape(str(CONFIG.get('dataset_version') or '—'))}</b></span>
        <span class="chip">Validation accuracy <b>{val_acc}</b></span>
        <span class="chip">Threshold <b>{threshold:.2f}</b></span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_cam, tab_upload, tab_perf, tab_guide = st.tabs(
    ["📷 Camera Recognition", "🖼️ Upload Image", "📊 Model Performance", "🔤 SIBI Alphabet Guide"])

with tab_cam:
    st.markdown("<div class='info'>This tab takes a <b>single snapshot</b> with the camera; it is not "
                "continuous streaming. For live recognition with bounding box, FPS and temporal smoothing "
                "run <code>python sibi_camera_recognition.py</code>.</div>", unsafe_allow_html=True)
    picture = st.camera_input("Show one SIBI letter with your hand and take a picture")
    if picture is not None:
        analyze_and_show(picture, "Captured image")

with tab_upload:
    st.markdown("<div class='info'>Upload a photo of one hand showing a SIBI letter. "
                "Good lighting and a plain background give the best results.</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Choose a JPG, JPEG or PNG image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        analyze_and_show(uploaded, uploaded.name)

with tab_perf:
    if metrics is None:
        st.markdown("<div class='info'>No evaluation results yet. Run SIBI_CNN.ipynb and copy "
                    "<code>results/metrics.json</code> (and the other files in <code>results/</code>) "
                    "into this project.</div>", unsafe_allow_html=True)
    else:
        sizes = metrics.get("dataset_size", {})
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            tile(f"{metrics['training_accuracy'] * 100:.1f}%", "Training accuracy (no augmentation)")
        with c2:
            tile(f"{metrics['validation_accuracy'] * 100:.1f}%", "Validation accuracy")
        with c3:
            tile(f"{metrics['test_accuracy'] * 100:.1f}%", "Official test accuracy")
        with c4:
            tile(f"{sizes.get('train', '-')} / {sizes.get('val', '-')} / {sizes.get('test', '-')}",
                 "Images train / val / test")
        st.write("")

        test_eval = metrics.get("evaluation", {}).get("test_official", {})
        val_eval = metrics.get("evaluation", {}).get("validation", {})
        rows = []
        for name, ev in [("Validation", val_eval), ("Official test", test_eval),
                         ("Additional independent test", metrics.get("evaluation", {}).get("extra_independent_test"))]:
            if ev:
                rows.append({"Set": name, "Images": ev.get("n_images"),
                             "Accuracy": ev.get("accuracy"), "Precision (macro)": ev.get("precision_macro"),
                             "Recall (macro)": ev.get("recall_macro"), "F1-score (macro)": ev.get("f1_macro"),
                             "F1-score (weighted)": ev.get("f1_weighted")})
        if rows:
            st.markdown("<div class='card-title'>Evaluation metrics</div>", unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(rows).style.format(
                {k: "{:.4f}" for k in ["Accuracy", "Precision (macro)", "Recall (macro)",
                                       "F1-score (macro)", "F1-score (weighted)"]}),
                hide_index=True)
        n_test = test_eval.get("n_images") or sizes.get("test")
        if n_test:
            st.markdown(f"<div class='info'>The official test set has {n_test} images, so one wrong prediction "
                        f"changes test accuracy by {100 / n_test:.2f} percentage points. Validation accuracy is "
                        "the main measure; high test accuracy does not guarantee the same performance for "
                        "new signers or webcam conditions.</div>", unsafe_allow_html=True)

        history = read_csv(str(RESULTS_DIR / "training_history.csv"))
        if history is not None and len(history):
            h1, h2 = st.columns(2, gap="medium")
            with h1:
                st.markdown("<div class='card-title'>Accuracy</div>", unsafe_allow_html=True)
                st.line_chart(history.set_index("epoch")[["accuracy", "val_accuracy"]]
                              .rename(columns={"accuracy": "train", "val_accuracy": "validation"}),
                              color=[TEAL, AMBER])
            with h2:
                st.markdown("<div class='card-title'>Loss</div>", unsafe_allow_html=True)
                st.line_chart(history.set_index("epoch")[["loss", "val_loss"]]
                              .rename(columns={"loss": "train", "val_loss": "validation"}),
                              color=[TEAL, AMBER])

        cm_path = RESULTS_DIR / "confusion_matrix.png"
        cm_val_path = RESULTS_DIR / "confusion_matrix_validation.png"
        if cm_path.exists() or cm_val_path.exists():
            st.markdown("<div class='card-title'>Confusion matrix</div>", unsafe_allow_html=True)
            m1, m2 = st.columns(2, gap="medium")
            if cm_val_path.exists():
                m1.image(str(cm_val_path), caption="Validation set")
            if cm_path.exists():
                m2.image(str(cm_path), caption="Official test set")

        report = read_csv(str(RESULTS_DIR / "classification_report_validation.csv"))
        if report is not None:
            with st.expander("Classification report (validation set)"):
                st.dataframe(report.rename(columns={"Unnamed: 0": "class"}), hide_index=True)
        st.markdown(f"<div class='muted'>Model size {metrics.get('model_size_mb', '-')} MB · "
                    f"generated {metrics.get('generated_at', '-')}</div>", unsafe_allow_html=True)

with tab_guide:
    st.markdown("<div class='info'>Reference images from the training set of the SIBI dataset (one sample per "
                "letter). J and Z involve hand movement; a static image shows only one moment of the "
                "gesture.</div>", unsafe_allow_html=True)
    available = [l for l in LETTERS if (ASSETS_DIR / f"{l}.jpg").exists()]
    if not available:
        st.markdown("<div class='info'>Alphabet images not found. They are generated by SIBI_CNN.ipynb "
                    "(Section 27) in <code>assets/alphabet/</code>.</div>", unsafe_allow_html=True)
    else:
        cols_per_row = 6
        for start in range(0, len(LETTERS), cols_per_row):
            cols = st.columns(cols_per_row, gap="small")
            for col, letter in zip(cols, LETTERS[start:start + cols_per_row]):
                path = ASSETS_DIR / f"{letter}.jpg"
                with col:
                    if path.exists():
                        st.image(str(path))
                        st.markdown(f"<div class='letter-cap'>{letter}</div>", unsafe_allow_html=True)

st.markdown("<div class='muted' style='text-align:center;margin-top:2rem'>Academic project · "
            "SIBI Alphabet Recognition Using Convolutional Neural Network</div>", unsafe_allow_html=True)
