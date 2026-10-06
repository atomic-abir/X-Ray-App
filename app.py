"""Streamlit app: Multi-Class X-ray Image Classification Using Transfer Learning."""

import os

import numpy as np
import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

import utils

st.set_page_config(page_title="X-ray Body Part Classifier", page_icon="🩻", layout="wide")

# --- Uncertainty thresholds (human-in-the-loop) ---
LOW_CONFIDENCE = 0.70     # top-1 probability below this always needs a manual check
HIGH_CONFIDENCE = 0.90    # top-1 probability at or above this counts as high confidence
MIN_MARGIN = 0.20         # minimum top-1 minus top-2 gap; a smaller gap means the model is torn

# --- Out-of-distribution guard (X-rays are grayscale, colour photos are not) ---
COLOR_LIMIT = 15.0        # mean channel difference above this -> reject as a colour photo
COLOR_WARN = 8.0          # above this -> slight colour tint; prediction still shown but flagged

SAMPLES_DIR = os.path.join(utils.BASE_DIR, "samples")


@st.cache_resource(show_spinner="Loading model ...")
def get_model():
    """Model, Grad-CAM head, GAP-feature model and the fitted OOD statistics."""
    model = utils.load_model()
    return (model, utils.build_gradcam(model), utils.build_feature_model(model),
            utils.load_ood_stats())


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
        "feature-distance check against the training X-rays. Unusual X-rays may still "
        "be flagged, and some non-X-rays may still pass."
    )

# ---------------- Load model ----------------
try:
    classes, image_size, info = utils.load_labels()
    model, grad_tuple, feat_model, ood_stats = get_model()
except Exception as e:
    st.error(f"Could not load the model.\n\n{e}")
    st.stop()

st.title("X-ray Body Part Classifier")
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
# The classifier is closed-set: it returns one of the 7 classes for ANY input.
# X-rays are grayscale, so a strong colour cast means this is not an X-ray at all.
color_score = utils.colorfulness(pil)
color_rejected = color_score > COLOR_LIMIT

if color_rejected:
    st.error(
        "This does not look like an X-ray: the image is in colour, but X-rays are "
        "grayscale. The model only knows 7 X-ray body parts, so its prediction for "
        "this image would be meaningless."
    )
    st.image(pil, width=320)
    if not st.checkbox("Show the prediction anyway (for demonstration)"):
        st.stop()
elif color_score > COLOR_WARN:
    st.warning(
        "The image has a slight colour tint. If this is a photo of an X-ray film, "
        "the result may be less reliable."
    )

# ---------------- Preprocess ----------------
rgb, x = utils.preprocess(pil, image_size)

# ---------------- Feature-distance guard (Mahalanobis, Lee et al. 2018) ----------------
# The colour guard only catches colour images. This one compares the model's own
# 1280-d GAP features with the training X-rays, so grayscale documents and
# black-and-white photos are rejected too.
ood_score = ood_threshold = None
ood_flagged = False

if ood_stats is None:
    st.info(
        "Feature-distance check is not set up yet. Run build_ood_stats.py once "
        "(see README) to reject documents and photos that are not X-rays."
    )
else:
    ood_score, ood_threshold, ood_flagged = utils.ood_check(feat_model, ood_stats, x)
    if ood_flagged and not color_rejected:
        st.error(
            f"This image does not look like the X-rays the model was trained on "
            f"(distance {ood_score:.0f}, limit {ood_threshold:.0f}). It may be a "
            "document, a photo, or an unusual X-ray. The prediction would not be reliable."
        )
        st.image(pil, width=320)
        if not st.checkbox("Show the prediction anyway (for demonstration)",
                           key="ood_override"):
            st.stop()

# ---------------- Predict ----------------
probs, ms = utils.predict(model, x)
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
            f"**{top}** ({top_p:.1%}) and **{second}** ({second_p:.1%}). "
            "Please verify with a radiologist. "
            "Use 'Explain class' on the right to compare both."
        )
    elif top_p < HIGH_CONFIDENCE:
        st.info(
            f"Likely **{top}**, but not fully certain "
            f"(next: {second}, {second_p:.1%}). A quick visual check is recommended."
        )
    else:
        st.success("High confidence.")
    st.caption(f"Inference time: {ms:.0f} ms (CPU, single image)")
    if ood_score is not None:
        st.caption(
            f"X-ray similarity check: distance {ood_score:.0f} / limit {ood_threshold:.0f} "
            f"({'FAILED' if ood_flagged else 'passed'}) · colour score {color_score:.1f}"
        )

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
    cam = utils.gradcam(grad_tuple, x, classes.index(target), image_size)
    t1, t2 = st.tabs(["Heatmap", "Original"])
    t1.image(utils.overlay(rgb, cam, alpha), caption=f"Regions supporting '{target}'",
             width="stretch")
    t2.image(rgb, caption="Input (resized to 224×224)", width="stretch")
