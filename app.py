"""Streamlit UI for YOLOv8 grocery shelf object detection.

Run locally on macOS:
streamlit run app.py

Put trained .pt files into the models/ folder, or keep the default runs/detect paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="YOLOv8 Grocery Shelf Detector", layout="wide")

DEFAULT_MODEL_PATHS = {
    "YOLOv8n - optimizer auto": "runs/detect/y8n_auto/weights/best.pt",
    "YOLOv8n - AdamW": "runs/detect/y8n_adamw/weights/best.pt",
    "YOLOv8n - SGD": "runs/detect/y8n_sgd/weights/best.pt",
    "YOLOv8s - best optimizer": "runs/detect/y8s_best_adamw/weights/best.pt",
}


def discover_models() -> Dict[str, str]:
    models = {name: path for name, path in DEFAULT_MODEL_PATHS.items() if Path(path).exists()}

    model_folder = Path("models")
    if model_folder.exists():
        for pt in sorted(model_folder.glob("*.pt")):
            models[pt.stem] = str(pt)

    return models


@st.cache_resource
def load_model(path: str) -> YOLO:
    return YOLO(path)


st.title("Multi-Object Detection on Grocery Shelf Images")
st.write(
    "Upload one or more images, choose a trained model, and adjust the confidence threshold. "
    "The left side shows the original image; the right side shows predicted bounding boxes."
)

model_options = discover_models()
if not model_options:
    st.error(
        "No trained model weights found. Put .pt files in the models/ folder or train the models first."
    )
    st.stop()

selected_model_name = st.sidebar.selectbox("Select model", list(model_options.keys()))
confidence = st.sidebar.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
image_size = st.sidebar.selectbox("Inference image size", [416, 512, 640, 768], index=2)

model_path = model_options[selected_model_name]
model = load_model(model_path)

uploaded_files = st.file_uploader(
    "Upload test images",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload images to run detection.")
    st.stop()

for uploaded_file in uploaded_files:
    st.subheader(uploaded_file.name)
    image = Image.open(uploaded_file).convert("RGB")

    results = model.predict(np.array(image), conf=confidence, imgsz=image_size, verbose=False)
    result = results[0]

    # Ultralytics returns an annotated NumPy image. Convert BGR-like output to RGB for Streamlit.
    annotated = result.plot()
    annotated = annotated[..., ::-1]

    left, right = st.columns(2)
    with left:
        st.caption("Original image")
        st.image(image, use_container_width=True)
    with right:
        st.caption(f"Predictions using {selected_model_name}")
        st.image(annotated, use_container_width=True)

    if len(result.boxes) == 0:
        st.warning("No objects detected at this threshold. Try lowering the confidence slider.")
    else:
        rows = []
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            class_name = result.names[class_id]
            conf = float(box.conf[0].item())
            rows.append({"class": class_name, "confidence": round(conf, 3)})
        st.dataframe(rows, use_container_width=True)
