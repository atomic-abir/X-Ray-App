# X-ray Body Part Classifier (Streamlit)

Fine-tuned MobileNetV2 that classifies an X-ray into Chest, Hand, Head, Leg, Neck, Pelvis or Teeth,
with a Grad-CAM heatmap. Runs locally on CPU.

## Live demo

<!-- Paste the Streamlit Community Cloud URL here after deploying. -->
**Not deployed yet.** The app will be available at:

<https://REPLACE-ME.streamlit.app>

Deployed from `main` via [share.streamlit.io](https://share.streamlit.io) with `app.py` as the
entry point. Set **Python 3.12** under *Advanced settings*: `tensorflow==2.20.0` has no wheel
for Python 3.13 or newer.

## Folder

```
xray-app/
├── app.py              Streamlit UI
├── utils.py            model loading, preprocessing, prediction, Grad-CAM, input guards
├── test_model.py       quick check before running the app
├── build_ood_stats.py  run once: fits the X-ray similarity check
├── requirements.txt
├── samples/            optional: put a few X-rays here for the demo
└── model/
    ├── xray_classifier.keras
    ├── class_labels.json
    └── ood_stats.npz   created by build_ood_stats.py
```

## Setup (Windows, once)

Use Python 3.11 or 3.12. Open the `xray-app` folder in VS Code, then in the terminal:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux: `source venv/bin/activate` instead of the second line.

## Run

```
venv\Scripts\activate
python test_model.py
streamlit run app.py
```

The browser opens at http://localhost:8501.

## One-time: build the X-ray similarity check

The model is a closed-set classifier: it always returns one of the 7 classes, even for an
input that is not an X-ray. Two guards reject such inputs. The colour check works out of
the box. The feature-distance check needs statistics fitted on the training X-rays once:

```
venv\Scripts\python.exe build_ood_stats.py "C:\path\to\Augmented Dataset"
```

The folder may hold the 7 class folders (Chest, Hand, Head, Leg, Neck, Pelvis, Teeth) at
any depth; names are matched case-insensitively. The script prints:

- images found per class, and the 80% fit / 20% calibration split
- the distance threshold (99th percentile of the held-out X-rays)
- the share of real X-rays flagged, which should be about 1%
- a sanity check on three grayscale non-X-rays (text page, gradient, noise), each of
  which should come out `rejected`

It writes `model/ood_stats.npz` (about 6 MB). **Restart the app afterwards**, because the
statistics are loaded once and cached. Until that file exists the app still runs normally
and shows a note that the check is not set up.

Method: one Gaussian per class over the model's 1280-d GlobalAveragePooling2D features
with a shared, shrunk covariance matrix. The score is the squared Mahalanobis distance to
the nearest class mean (Lee et al., 2018). A high score means the image does not look like
the X-rays the model was trained on.

## Preprocessing (same as training)

RGB → 224×224 (nearest) → `mobilenet_v2.preprocess_input` (scales to [-1, 1]). No `/255`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Model file not found` | Put `xray_classifier.keras` in `model/`. If the browser saved it as `.zip`, rename it to `.keras`. |
| `pip` cannot find tensorflow 2.20.0 | Your Python is too new or too old. Install Python 3.11. |
| `streamlit` not recognised | Activate the venv first (`venv\Scripts\activate`). |
