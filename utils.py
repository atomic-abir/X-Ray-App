"""Model loading, preprocessing, prediction and Grad-CAM for the X-ray classifier.

The preprocessing here must match training exactly:
RGB -> 224x224 (nearest) -> float32 -> mobilenet_v2.preprocess_input ([-1, 1]).
"""

import json
import os
import time

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications import mobilenet_v2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "xray_classifier.keras")
LABELS_PATH = os.path.join(BASE_DIR, "model", "class_labels.json")
OOD_PATH = os.path.join(BASE_DIR, "model", "ood_stats.npz")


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


def preprocess(pil_image, image_size=(224, 224)):
    """Return (display_rgb_uint8, model_input) for one PIL image."""
    rgb = pil_image.convert("RGB")                         # grayscale X-ray -> 3 channels
    rgb = rgb.resize((image_size[1], image_size[0]), Image.NEAREST)   # same as Keras load_img
    arr = np.asarray(rgb, dtype=np.float32)
    x = mobilenet_v2.preprocess_input(arr.copy())[None]    # [-1, 1], batch of 1
    return arr.astype(np.uint8), x


def colorfulness(pil_image):
    """Mean absolute difference between the RGB channels (0-255 scale).

    X-rays are grayscale, so R == G == B and the score is ~0-5 (only JPEG artefacts).
    Colour photos usually score well above 20. Used as a cheap out-of-distribution
    guard, because the classifier is closed-set and would otherwise label anything.
    """
    rgb = pil_image.convert("RGB").resize((128, 128), Image.NEAREST)
    arr = np.asarray(rgb, dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    return float(np.mean([np.abs(r - g).mean(),
                          np.abs(g - b).mean(),
                          np.abs(r - b).mean()]))


def predict(model, x):
    """Return (probabilities, inference_ms) for a preprocessed batch of one."""
    t0 = time.perf_counter()
    probs = model(x, training=False).numpy()[0]
    ms = (time.perf_counter() - t0) * 1000
    return probs, ms


def build_feature_model(model):
    """Model that outputs the 1280-d GlobalAveragePooling2D features.

    model.inputs[0] (not model.inputs) avoids a Keras input-structure warning.
    """
    gap = next(l for l in model.layers if isinstance(l, GlobalAveragePooling2D))
    return tf.keras.Model(model.inputs[0], gap.output)


def load_ood_stats(path=OOD_PATH):
    """Fitted Gaussian statistics for the distance check, or None if not built yet."""
    if not os.path.exists(path):
        return None
    with np.load(path) as d:
        return {"means": d["means"].astype(np.float64),        # (classes, 1280)
                "precision": d["precision"].astype(np.float64),  # (1280, 1280)
                "threshold": float(d["threshold"])}


def mahalanobis_scores(features, stats):
    """Squared Mahalanobis distance to the NEAREST class mean, one score per row.

    Shared precision matrix across classes (Lee et al., 2018).
    """
    f = np.asarray(features, dtype=np.float64)
    diffs = f[:, None, :] - stats["means"][None, :, :]          # (n, classes, 1280)
    m = np.einsum("ncd,de,nce->nc", diffs, stats["precision"], diffs)
    return m.min(axis=1)


def ood_check(feat_model, stats, x):
    """Return (score, threshold, is_ood) for one preprocessed batch of size 1."""
    feats = feat_model(x, training=False).numpy()
    score = float(mahalanobis_scores(feats, stats)[0])
    threshold = float(stats["threshold"])
    return score, threshold, bool(score > threshold)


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
    import matplotlib.cm as cm
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.float32)
    out = (1 - alpha) * rgb_uint8.astype(np.float32) + alpha * heat
    return np.clip(out, 0, 255).astype(np.uint8)
