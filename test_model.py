"""Quick check before launching Streamlit: python test_model.py [optional_image_path]"""

import os
import sys

import numpy as np
from PIL import Image

import utils

classes, size, info = utils.load_labels()
print("Classes   :", classes)

model = utils.load_model()
print("Model     : loaded,", model.count_params(), "parameters, input", model.input_shape)

x = np.random.uniform(-1, 1, (1, *size, 3)).astype("float32")
probs, ms = utils.predict(model, x)
print(f"Random    : probabilities sum to {probs.sum():.3f}, {ms:.0f} ms")

cam = utils.gradcam(utils.build_gradcam(model), x, int(probs.argmax()), size)
print(f"Grad-CAM  : shape {cam.shape}, range {cam.min():.2f}-{cam.max():.2f}")

if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
    rgb, xi = utils.preprocess(Image.open(sys.argv[1]), size)
    p, ms = utils.predict(model, xi)
    print(f"Image     : {os.path.basename(sys.argv[1])} -> {classes[int(p.argmax())]} "
          f"({p.max() * 100:.1f}%), {ms:.0f} ms")

print("\nAll checks passed. Run: streamlit run app.py")
