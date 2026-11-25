"""X-ray Body Part Classifier (single-file version).

Multi-Class X-ray Image Classification Using Transfer Learning
Md. Abir Mahmud Mollah | Supervisor: Fatema Tuj Johora | DIU CSE

Run:
    pip install -r requirements.txt
    streamlit run app.py

Folder layout:
    app.py
    requirements.txt
    model/xray_classifier.keras
    model/class_labels.json
    model/ood_stats.npz      (optional: second non-X-ray guard)
    samples/                 (optional: sample images)

Modes:
    Single image : prediction, confidence, uncertainty warning, Grad-CAM.
    Batch        : many images -> sorted into body-part folders -> one ZIP + results.csv.
Nothing is saved on the server; images stay in memory for the session only.
"""

import io
import json
import os
import time
import zipfile
from collections import Counter
from datetime import datetime

import altair as alt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.applications import mobilenet_v2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "xray_classifier.keras")
LABELS_PATH = os.path.join(BASE_DIR, "model", "class_labels.json")
OOD_PATH = os.path.join(BASE_DIR, "model", "ood_stats.npz")


# =====================================================================
# 1. Model, preprocessing, prediction, OOD guard, Grad-CAM
# =====================================================================
def load_labels(path=LABELS_PATH):
    """Read class names and input size from class_labels.json."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Label file not found: {path}")
    with open(path) as f:
        info = json.load(f)
    return info["classes"], tuple(info.get("image_size", [224, 224])), info


def load_model(path=MODEL_PATH):
    """Load the trained model without the optimizer, and run one warm-up call."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            "Put xray_classifier.keras inside the 'model' folder. "
            "If your browser renamed it to .zip, rename it back to .keras."
        )
    model = tf.keras.models.load_model(path, compile=False)
    h, w = model.input_shape[1:3]
    model(np.zeros((1, h, w, 3), dtype=np.float32), training=False)   # warm-up (graph build)
    return model


def colorfulness(pil_image):
    """Mean channel difference (0-255). X-rays are grayscale, so this is near 0.

    Colour photos (people, objects) score well above 15. This is a simple
    out-of-distribution guard, not a learned detector.
    """
    small = pil_image.convert("RGB").resize((128, 128))
    a = np.asarray(small, dtype=np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return float((np.abs(r - g).mean() + np.abs(g - b).mean() + np.abs(r - b).mean()) / 3)


def preprocess(pil_image, image_size=(224, 224)):
    """Return (display_rgb_uint8, model_input) for one PIL image."""
    rgb = pil_image.convert("RGB")                         # grayscale X-ray -> 3 channels
    rgb = rgb.resize((image_size[1], image_size[0]), Image.NEAREST)   # same as Keras load_img
    arr = np.asarray(rgb, dtype=np.float32)
    x = mobilenet_v2.preprocess_input(arr.copy())[None]    # [-1, 1], batch of 1
    return arr.astype(np.uint8), x


def predict(model, x):
    """Return (probabilities, inference_ms) for a preprocessed batch of one."""
    t0 = time.perf_counter()
    probs = model(x, training=False).numpy()[0]
    ms = (time.perf_counter() - t0) * 1000
    return probs, ms


def build_feature_model(model):
    """Model that outputs the 1280-d GlobalAveragePooling2D feature vector."""
    gap = next(l for l in model.layers if isinstance(l, GlobalAveragePooling2D))
    return tf.keras.Model(model.inputs[0], gap.output)


def load_ood_stats(path=OOD_PATH):
    """Load class means, shared precision matrix and threshold (from build_ood_stats.py).

    Returns None if the file does not exist yet.
    """
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return {"means": d["means"].astype(np.float64),
            "precision": d["precision"].astype(np.float64),
            "threshold": float(d["threshold"])}


def mahalanobis_scores(features, stats):
    """Squared Mahalanobis distance of each feature row to its nearest class mean."""
    f = np.atleast_2d(features).astype(np.float64)
    diffs = f[:, None, :] - stats["means"][None, :, :]               # (n, classes, d)
    d2 = np.einsum("ncd,de,nce->nc", diffs, stats["precision"], diffs)
    return d2.min(axis=1)


def ood_check(feat_model, stats, x):
    """Return (score, threshold, is_ood). Higher score = less like the training X-rays."""
    f = feat_model(x, training=False).numpy()
    score = float(mahalanobis_scores(f, stats)[0])
    return score, stats["threshold"], score > stats["threshold"]


def build_gradcam(model):
    """Create a model that outputs the last conv feature map and the pre-logit features.

    The feature map is the input of GlobalAveragePooling2D, found by type,
    so this works for any backbone with the same head.
    """
    gap = next(l for l in model.layers if isinstance(l, GlobalAveragePooling2D))
    final = model.layers[-1]
    if not isinstance(final, Dense):
        raise ValueError("Last layer is not Dense; Grad-CAM head lookup failed.")
    grad_model = tf.keras.Model(model.inputs[0], [gap.input, final.input])
    kernel = tf.convert_to_tensor(final.kernel)
    bias = tf.convert_to_tensor(final.bias)
    return grad_model, kernel, bias


def gradcam(grad_tuple, x, class_idx, image_size=(224, 224)):
    """Grad-CAM heatmap in [0, 1] for one class.

    The score is the class LOGIT (before softmax). Softmax saturates for confident
    predictions, which makes its gradients near zero and the map blank.
    """
    grad_model, kernel, bias = grad_tuple
    x = tf.convert_to_tensor(x, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv, feats = grad_model(x, training=False)
        logits = tf.matmul(feats, kernel) + bias
        score = logits[:, class_idx]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))                       # one weight per channel
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], image_size).numpy()[..., 0]
    return np.clip(cam, 0, 1)


def overlay(rgb_uint8, cam, alpha=0.4):
    """Blend a jet-coloured heatmap onto the image. Returns uint8 RGB."""
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.float32)
    out = (1 - alpha) * rgb_uint8.astype(np.float32) + alpha * heat
    return np.clip(out, 0, 255).astype(np.uint8)


# =====================================================================
# 2. Batch mode: classify many X-rays and sort them into folders
# =====================================================================
MAX_FILES = 300
BATCH = 32
REJECTED = "Rejected_Not_Xray"
UNCERTAIN = "Uncertain_Manual_Check"
UNREADABLE = "Unreadable_File"


def _unique(name, used):
    """Avoid overwriting when two uploads have the same file name."""
    base, ext = os.path.splitext(name)
    out, k = name, 1
    while out.lower() in used:
        out = f"{base}_{k}{ext}"
        k += 1
    used.add(out.lower())
    return out


def classify_all(files, classes, image_size, model, feat_model, ood_stats, th):
    """Return a list of result dicts, one per uploaded file."""
    rows, ready = [], []          # ready = (row index, model input)
    used = set()
    bar = st.progress(0.0, text="Reading images ...")
    for i, f in enumerate(files):
        data = f.getvalue()
        row = {"File": _unique(f.name, used), "Prediction": "-", "Confidence (%)": None,
               "Second guess": "-", "Folder": UNREADABLE, "Note": "", "_bytes": data, "_thumb": None}
        try:
            pil = Image.open(io.BytesIO(data))
            pil.load()
        except (UnidentifiedImageError, OSError):
            row["Note"] = "Not a readable image"
            rows.append(row)
            continue
        rgb, x = preprocess(pil, image_size)
        row["_thumb"] = rgb
        color = colorfulness(pil)
        if color > th["color_limit"]:
            row.update(Folder=REJECTED, Note=f"Colour image (score {color:.1f})")
        rows.append(row)
        if row["Folder"] != REJECTED:
            ready.append((len(rows) - 1, x))
        bar.progress((i + 1) / len(files) * 0.4, text=f"Reading images ... {i + 1}/{len(files)}")

    # Predict in small batches (fast on CPU, low memory)
    for start in range(0, len(ready), BATCH):
        chunk = ready[start:start + BATCH]
        xb = np.concatenate([x for _, x in chunk], axis=0)
        probs = model(xb, training=False).numpy()
        scores = (mahalanobis_scores(feat_model(xb, training=False).numpy(), ood_stats)
                  if ood_stats is not None else [None] * len(chunk))
        for (idx, _), p, sc in zip(chunk, probs, scores):
            row = rows[idx]
            order = np.argsort(p)[::-1]
            top_p, sec_p = float(p[order[0]]), float(p[order[1]])
            row.update({"Prediction": classes[order[0]], "Confidence (%)": round(top_p * 100, 1),
                        "Second guess": f"{classes[order[1]]} ({sec_p * 100:.1f}%)"})
            if sc is not None and sc > ood_stats["threshold"]:
                row.update(Folder=REJECTED, Note=f"Not like training X-rays (distance {sc:.0f})")
            elif top_p < th["low"] or top_p - sec_p < th["margin"]:
                row.update(Folder=UNCERTAIN, Note=f"Model unsure; best guess {classes[order[0]]}")
            else:
                row["Folder"] = classes[order[0]]
        done = min(start + BATCH, len(ready))
        bar.progress(0.4 + 0.6 * done / max(len(ready), 1), text=f"Classifying ... {done}/{len(ready)}")
    bar.empty()
    return rows


def results_table(rows):
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    df.insert(0, "No.", range(1, len(df) + 1))
    df["Specialist verdict (Correct/Wrong)"] = ""
    return df


def build_zip(rows, df):
    """Folder per body part + results.csv. Original files, unchanged."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for r in rows:
            z.writestr(f"{r['Folder']}/{r['File']}", r["_bytes"])
        z.writestr("results.csv", df.to_csv(index=False))
    return buf.getvalue()


def run_batch(classes, image_size, model, feat_model, ood_stats, th):
    st.write("Upload many X-rays at once. Each image is classified and placed in a folder for "
             "its body part. Download everything as one ZIP and send it to the specialist.")

    files = st.file_uploader("Upload X-rays (you can select many files)",
                             type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True)
    if not files:
        st.info(f"Select up to {MAX_FILES} images. Nothing is stored on the server.")
        st.stop()
    if len(files) > MAX_FILES:
        st.warning(f"{len(files)} files selected. Only the first {MAX_FILES} will be used.")
        files = files[:MAX_FILES]

    key = tuple((f.name, f.size) for f in files)
    if st.session_state.get("batch_key") != key:          # new upload -> classify again
        st.session_state.batch_rows = classify_all(files, classes, image_size,
                                                   model, feat_model, ood_stats, th)
        st.session_state.batch_key = key
    rows = st.session_state.batch_rows
    df = results_table(rows)

    # ---- Summary ----
    counts = Counter(r["Folder"] for r in rows)
    st.subheader(f"Summary: {len(rows)} images")
    cols = st.columns(len(classes))
    for c, name in zip(cols, classes):
        c.metric(name, counts.get(name, 0))
    extra = [f"{n}: {counts[n]}" for n in (UNCERTAIN, REJECTED, UNREADABLE) if counts.get(n)]
    if extra:
        st.warning(" · ".join(extra) + ". These need a manual look.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download sorted ZIP (folders + results.csv)", build_zip(rows, df),
                       file_name=f"xray_sorted_{stamp}.zip", mime="application/zip",
                       type="primary", width="stretch")
    c2.download_button("⬇️ Download results.csv only", df.to_csv(index=False),
                       file_name=f"xray_results_{stamp}.csv", mime="text/csv", width="stretch")

    # ---- Table ----
    st.subheader("Results")
    st.dataframe(df.drop(columns=["Specialist verdict (Correct/Wrong)"]), hide_index=True,
                 width="stretch")

    # ---- Gallery by folder ----
    st.subheader("Images by folder")
    for name in classes + [UNCERTAIN, REJECTED]:
        group = [r for r in rows if r["Folder"] == name and r["_thumb"] is not None]
        if not group:
            continue
        with st.expander(f"{name} ({len(group)})", expanded=False):
            grid = st.columns(6)
            for i, r in enumerate(group[:60]):
                conf = f"{r['Confidence (%)']}%" if r["Confidence (%)"] is not None else ""
                grid[i % 6].image(r["_thumb"], caption=f"{r['File']} {conf}", width="stretch")
            if len(group) > 60:
                st.caption(f"Showing 60 of {len(group)}. All are in the ZIP.")


# =====================================================================
# 3. Streamlit app
# =====================================================================
st.set_page_config(page_title="X-ray Body Part Classifier", page_icon="🩻", layout="wide")

LOW_CONFIDENCE = 0.70   # below this top probability -> manual check
HIGH_CONFIDENCE = 0.90  # at or above this (with a clear margin) -> confident
MIN_MARGIN = 0.20       # top-1 minus top-2 below this -> the two classes are too close
COLOR_LIMIT = 15.0   # mean channel difference; X-rays ~0-5, colour photos usually > 20
COLOR_WARN = 8.0     # between WARN and LIMIT: slight colour, probably a tinted scan or photo of a film
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")


@st.cache_resource(show_spinner="Loading model ...")
def get_model():
    model = load_model()
    return model, build_gradcam(model), build_feature_model(model), load_ood_stats()


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("🩻 About")
    st.markdown(
        "**Multi-Class X-ray Image Classification Using Transfer Learning**\n\n"
        "Md. Abir Mahmud Mollah  \n"
        "Supervisor: Fatema Tuj Johora  \n"
        "Co-Supervisor: Abdullah Al-Amin  \n"
        "Dept. of CSE, Daffodil International University"
    )
    st.divider()
    st.markdown(
        "**Model:** MobileNetV2, fine-tuned  \n"
        "**Classes:** Chest, Hand, Head, Leg, Neck, Pelvis, Teeth  \n"
        "**Test accuracy:** 98.41% (189 images)  \n"
        "**Size:** 13 MB · 0.31 GMACs"
    )
    st.divider()
    st.caption(
        "Research prototype, not for clinical diagnosis. The model always picks one of "
        "the 7 classes. Two guards reject non-X-ray inputs: a colour check, and a "
        "feature-distance check against the training X-rays. Unusual X-rays may still be "
        "flagged, and some non-X-rays may still pass."
    )

# ---------------- Load model ----------------
try:
    classes, image_size, info = load_labels()
    model, grad_tuple, feat_model, ood_stats = get_model()
except Exception as e:
    st.error(f"Could not load the model.\n\n{e}")
    st.stop()

# ---------------- Header: title (left) + mode switch (right) ----------------
head_l, head_r = st.columns([3, 1], vertical_alignment="center")
mode = head_r.segmented_control("Mode", ["Single image", "Batch (many images)"],
                                default="Single image", key="mode",
                                help="Batch mode classifies many X-rays and sorts them into body-part folders.")
mode = mode or "Single image"      # clicking the selected option again clears it
head_l.title("Batch Mode: Sort Many X-rays" if mode.startswith("Batch") else "X-ray Body Part Classifier")

if mode.startswith("Batch"):
    run_batch(classes, image_size, model, feat_model, ood_stats,
              {"color_limit": COLOR_LIMIT, "low": LOW_CONFIDENCE, "margin": MIN_MARGIN})
    st.stop()

st.write("Upload an X-ray image. The model predicts the body part and shows where it looked.")

# ---------------- Input ----------------
uploaded = st.file_uploader("Upload X-ray", type=["jpg", "jpeg", "png", "bmp"])

samples = sorted(f for f in os.listdir(SAMPLES_DIR)
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))) if os.path.isdir(SAMPLES_DIR) else []
sample_choice = None
if samples and uploaded is None:
    sample_choice = st.selectbox("…or try a sample image", ["—"] + samples)

source = uploaded if uploaded is not None else (
    os.path.join(SAMPLES_DIR, sample_choice) if sample_choice and sample_choice != "—" else None)

if source is None:
    st.info("Upload an image to start.")
    st.stop()

try:
    pil = Image.open(source)
    pil.load()
except (UnidentifiedImageError, OSError):
    st.error("This file could not be read as an image. Please upload a JPG, PNG or BMP file.")
    st.stop()

# ---------------- Out-of-distribution guard ----------------
color_score = colorfulness(pil)
if color_score > COLOR_LIMIT:
    st.error(
        "This does not look like an X-ray: the image is in colour, but X-rays are grayscale. "
        "The model only knows 7 X-ray body parts, so its prediction for this image would be meaningless."
    )
    st.image(pil, width=320)
    if not st.checkbox("Show the prediction anyway (for demonstration)"):
        st.stop()
elif color_score > COLOR_WARN:
    st.warning("The image has a slight colour tint. If this is a photo of an X-ray film, "
               "the result may be less reliable.")

# ---------------- Predict ----------------
rgb, x = preprocess(pil, image_size)

# Guard 2: feature distance to the training X-rays (Mahalanobis on GAP features)
if ood_stats is None:
    st.info("Feature-distance check is not set up yet. Run build_ood_stats.py once "
            "(see README) to reject documents and photos that are not X-rays.")
    ood = None
else:
    ood = ood_check(feat_model, ood_stats, x)
    if ood[2] and color_score <= COLOR_LIMIT:
        st.error(
            "This image does not look like the X-rays the model was trained on "
            f"(distance {ood[0]:.0f}, limit {ood[1]:.0f}). It may be a document, a photo, "
            "or an unusual X-ray. The prediction would not be reliable."
        )
        st.image(pil, width=320)
        if not st.checkbox("Show the prediction anyway (for demonstration)", key="ood_override"):
            st.stop()

probs, ms = predict(model, x)
order = np.argsort(probs)[::-1]
top, top_p = classes[order[0]], float(probs[order[0]])
second, second_p = classes[order[1]], float(probs[order[1]])
margin = top_p - second_p

col_res, col_img = st.columns([1, 1], gap="large")

with col_res:
    st.subheader("Prediction")
    st.metric("Body part", top)
    st.progress(top_p, text=f"Confidence: {top_p * 100:.1f}%")
    if top_p < LOW_CONFIDENCE or margin < MIN_MARGIN:
        st.warning(
            f"**Uncertain — manual check needed.** The model is torn between "
            f"**{top}** ({top_p * 100:.1f}%) and **{second}** ({second_p * 100:.1f}%). "
            f"Please verify with a radiologist. Use 'Explain class' on the right to compare both.")
    elif top_p < HIGH_CONFIDENCE:
        st.info(f"Likely **{top}**, but not fully certain (next: {second}, {second_p * 100:.1f}%). "
                f"A quick visual check is recommended.")
    else:
        st.success("High confidence.")
    st.caption(f"Inference time: {ms:.0f} ms (CPU, single image)")
    if ood is not None:
        st.caption(f"X-ray similarity check: distance {ood[0]:.0f} / limit {ood[1]:.0f} "
                   f"({'passed' if not ood[2] else 'FAILED'}) · colour score {color_score:.1f}")

    df = pd.DataFrame({"Class": [classes[i] for i in order],
                       "Probability (%)": [round(float(probs[i]) * 100, 2) for i in order]})
    chart = (alt.Chart(df).mark_bar()
             .encode(x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 100])),
                     y=alt.Y("Class:N", sort="-x", title=None),
                     tooltip=["Class", "Probability (%)"])
             .properties(height=260))
    st.altair_chart(chart, width="stretch")

with col_img:
    st.subheader("Grad-CAM")
    c1, c2 = st.columns(2)
    target = c1.selectbox("Explain class", classes, index=int(order[0]),
                          help="Which class's evidence to show. Default is the predicted class.")
    alpha = c2.slider("Heatmap opacity", 0.0, 1.0, 0.40, 0.05)
    cam = gradcam(grad_tuple, x, classes.index(target), image_size)
    t1, t2 = st.tabs(["Heatmap", "Original"])
    t1.image(overlay(rgb, cam, alpha), caption=f"Regions supporting '{target}'",
             width="stretch")
    t2.image(rgb, caption="Input (resized to 224×224)", width="stretch")
