import os
import streamlit as st
from PIL import Image
import numpy as np
from ultralytics import YOLO

st.set_page_config(
    page_title="YOLOv8 Product Detection",
    layout="wide"
)

st.title("YOLOv8 Multi-Object Detection Demo")
st.write("Model: YOLOv8 Nano trained with optimizer='auto'")

MODEL_PATHS = [
    "runs/detect/runs/detect/y8n_auto/weights/best.pt",
    "runs/detect/y8n_auto/weights/best.pt",
]

model_path = None
for path in MODEL_PATHS:
    if os.path.exists(path):
        model_path = path
        break

if model_path is None:
    st.error("Could not find y8n_auto best.pt model.")
    st.write("Checked paths:")
    for path in MODEL_PATHS:
        st.code(path)
    st.stop()

@st.cache_resource
def load_model(path):
    return YOLO(path)

model = load_model(model_path)

st.success(f"Loaded model: {model_path}")

confidence = st.slider(
    "Confidence threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.25,
    step=0.05
)

uploaded_files = st.file_uploader(
    "Upload one or more images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        st.subheader(uploaded_file.name)

        image = Image.open(uploaded_file).convert("RGB")
        image_np = np.array(image)

        results = model.predict(
            source=image_np,
            conf=confidence,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        result_image = results[0].plot()

        col1, col2 = st.columns(2)

        with col1:
            st.write("Original image")
            st.image(image, use_container_width=True)

        with col2:
            st.write("Prediction result")
            st.image(result_image, channels="BGR", use_container_width=True)

        detected_boxes = len(results[0].boxes)
        st.write(f"Detected objects: {detected_boxes}")

        if detected_boxes > 0:
            class_names = results[0].names
            boxes = results[0].boxes

            for box in boxes:
                class_id = int(box.cls[0])
                confidence_score = float(box.conf[0])
                st.write(f"- {class_names[class_id]}: {confidence_score:.2f}")

        st.divider()
else:
    st.info("Upload images to run detection.")
