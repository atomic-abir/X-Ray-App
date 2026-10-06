"""Fit the X-ray similarity check (Mahalanobis distance on GAP features).

Run once:  venv\\Scripts\\python.exe build_ood_stats.py "<dataset folder>"

Method (Lee et al., 2018, "A Simple Unified Framework for Detecting
Out-of-Distribution Samples and Adversarial Attacks"): model the 1280-d
GlobalAveragePooling2D features of the training X-rays as one Gaussian per class
with a SHARED covariance matrix. The score of a new image is the squared
Mahalanobis distance to the nearest class mean. Images far from every class mean
are not X-rays of the kind the model was trained on.

Writes model/ood_stats.npz, which app.py loads automatically.
"""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw

import utils

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
FIT_FRACTION = 0.80      # 80% to fit the Gaussian, 20% held out to pick the threshold
PERCENTILE = 99.0        # threshold = 99th percentile -> about 1% of real X-rays flagged
SHRINKAGE = 0.10         # cov = 0.9*S + 0.1*(trace(S)/d)*I, keeps the inverse stable
BATCH = 32
SEED = 42


def list_images(folder):
    """Image files in one folder, ignoring macOS resource-fork files."""
    return sorted(f for f in os.listdir(folder)
                  if not f.startswith("._") and f.lower().endswith(EXTS))


def find_class_dirs(root, classes):
    """Locate each class folder anywhere under root, matching names case-insensitively."""
    wanted = {c.lower(): c for c in classes}
    found = {c: [] for c in classes}
    for dirpath, _dirnames, _files in os.walk(root):
        key = os.path.basename(dirpath).lower()
        if key in wanted:
            found[wanted[key]].append(dirpath)
    out = {}
    for c in classes:
        if found[c]:
            # if the same class name appears more than once, take the richest folder
            out[c] = max(found[c], key=lambda d: len(list_images(d)))
    return out


def extract_features(feat_model, paths, size):
    """GAP features for a list of image paths, in batches. Unreadable files are skipped."""
    chunks, buf, skipped = [], [], 0
    for p in paths:
        try:
            with Image.open(p) as im:
                im.load()
                _rgb, x = utils.preprocess(im, size)      # same preprocessing as the app
        except Exception as e:                            # report and keep going
            print(f"      skipped (unreadable): {os.path.basename(p)} ({e})")
            skipped += 1
            continue
        buf.append(x[0])
        if len(buf) == BATCH:
            chunks.append(feat_model(np.stack(buf), training=False).numpy())
            buf = []
    if buf:
        chunks.append(feat_model(np.stack(buf), training=False).numpy())
    feats = np.concatenate(chunks) if chunks else np.zeros((0, 1280), np.float32)
    return feats, skipped


def synthetic_non_xrays():
    """Three GRAYSCALE non-X-rays: the colour guard cannot catch these, so this one must."""
    out = []

    page = Image.new("L", (512, 512), 255)                 # white page with black text
    draw = ImageDraw.Draw(page)
    line = "Patient report 2026-10-06  diagnosis pending  lorem ipsum dolor sit amet"
    for i in range(16):
        draw.text((16, 18 + i * 30), line, fill=0)
    out.append(("white page with black text", page.convert("RGB")))

    ramp = np.tile(np.linspace(0, 255, 512), (512, 1)).astype(np.uint8)
    out.append(("horizontal gradient", Image.fromarray(np.stack([ramp] * 3, -1))))

    noise = np.random.default_rng(SEED).integers(0, 256, (512, 512), dtype=np.uint8)
    out.append(("random noise", Image.fromarray(np.stack([noise] * 3, -1))))
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        print("Error: give the dataset folder as the first argument.")
        return 1
    root = sys.argv[1]
    if not os.path.isdir(root):
        print(f"Error: not a folder: {root}")
        return 1

    classes, size, _info = utils.load_labels()
    print(f"Dataset   : {root}")
    print(f"Classes   : {classes}")
    print(f"Input size: {size}\n")

    print("Loading model ...")
    model = utils.load_model()
    feat_model = utils.build_feature_model(model)
    dim = feat_model.output_shape[-1]
    print(f"Feature dim: {dim}\n")

    class_dirs = find_class_dirs(root, classes)
    missing = [c for c in classes if c not in class_dirs]
    if missing:
        print(f"Error: no folder found for these classes: {missing}")
        return 1

    # ---------------- extract features, split 80 / 20 ----------------
    fit_feats, cal_feats_all, total_skipped = [], [], 0
    print("Extracting features")
    print(f"{'class':<10}{'images':>8}{'fit':>7}{'calib':>7}")
    for c in classes:
        folder = class_dirs[c]
        paths = [os.path.join(folder, f) for f in list_images(folder)]
        idx = np.random.default_rng(SEED).permutation(len(paths))   # shuffle, seed 42
        n_fit = int(round(FIT_FRACTION * len(paths)))
        fit_paths = [paths[i] for i in idx[:n_fit]]
        cal_paths = [paths[i] for i in idx[n_fit:]]

        f_fit, s1 = extract_features(feat_model, fit_paths, size)
        f_cal, s2 = extract_features(feat_model, cal_paths, size)
        total_skipped += s1 + s2
        fit_feats.append(f_fit)
        cal_feats_all.append(f_cal)
        print(f"{c:<10}{len(paths):>8}{len(f_fit):>7}{len(f_cal):>7}")

    if total_skipped:
        print(f"\nSkipped {total_skipped} unreadable file(s).")

    # ---------------- fit: per-class means + shared shrunk covariance ----------------
    means = np.stack([f.mean(axis=0) for f in fit_feats]).astype(np.float64)
    centred = np.concatenate([f - f.mean(axis=0) for f in fit_feats]).astype(np.float64)
    n_fit_total = len(centred)
    S = (centred.T @ centred) / n_fit_total
    cov = (1.0 - SHRINKAGE) * S + SHRINKAGE * (np.trace(S) / dim) * np.eye(dim)
    precision = np.linalg.inv(cov)
    print(f"\nFitted on {n_fit_total} images: {means.shape[0]} class means, "
          f"shared {dim}x{dim} covariance (shrinkage {SHRINKAGE:.2f}).")

    # ---------------- calibrate the threshold on the held-out 20% ----------------
    stats = {"means": means, "precision": precision}
    cal_feats = np.concatenate(cal_feats_all)
    cal_scores = utils.mahalanobis_scores(cal_feats, stats)
    threshold = float(np.percentile(cal_scores, PERCENTILE))
    flagged_pct = float((cal_scores > threshold).mean() * 100.0)

    print(f"\nCalibration on {len(cal_scores)} held-out X-rays")
    print(f"  distance  min {cal_scores.min():.0f}  median {np.median(cal_scores):.0f}  "
          f"max {cal_scores.max():.0f}")
    print(f"  threshold ({PERCENTILE:.0f}th percentile) = {threshold:.0f}")
    print(f"  real X-rays flagged: {flagged_pct:.2f}%")

    # ---------------- sanity check on grayscale non-X-rays ----------------
    stats_t = dict(stats, threshold=threshold)
    print("\nSanity check - grayscale non-X-rays (the colour guard cannot catch these)")
    all_rejected = True
    for name, img in synthetic_non_xrays():
        _rgb, x = utils.preprocess(img, size)
        score, thr, is_ood = utils.ood_check(feat_model, stats_t, x)
        colour = utils.colorfulness(img)
        print(f"  {name:<28} distance {score:>9.0f} / limit {thr:.0f}  "
              f"colour {colour:4.1f}  -> {'rejected' if is_ood else 'NOT rejected'}")
        all_rejected = all_rejected and is_ood

    # ---------------- save ----------------
    np.savez_compressed(utils.OOD_PATH,
                        means=means.astype(np.float32),
                        precision=precision.astype(np.float32),
                        threshold=threshold,
                        percentile=PERCENTILE,
                        n_fit=n_fit_total,
                        n_cal=len(cal_scores))
    mb = os.path.getsize(utils.OOD_PATH) / 1e6
    print(f"\nSaved {utils.OOD_PATH} ({mb:.1f} MB)")

    if not all_rejected:
        print("\nWARNING: a synthetic non-X-ray was NOT rejected; the threshold may be too high.")
    if flagged_pct > 3.0:
        print(f"\nWARNING: {flagged_pct:.2f}% of real X-rays flagged (expected about 1%).")
    print("\nDone. Restart the Streamlit app to pick up the new statistics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
