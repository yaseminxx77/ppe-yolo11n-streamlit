"""
PPE Object Detection — Streamlit web application.

Uses the YOLO11n model fine-tuned on the Ultralytics Construction-PPE dataset (best.pt).
The weights are loaded from a local `best.pt` if present, otherwise downloaded from a
Hugging Face model repository (set MODEL_REPO; set HF_TOKEN only if the repo is private).

Run locally:  streamlit run app.py
"""

import io
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")  # writable settings dir in containers
from ultralytics import YOLO  # noqa: E402

MODEL_REPO = os.getenv("MODEL_REPO", "YOUR_HF_USERNAME/ppe-yolo11n")
MODEL_FILE = os.getenv("MODEL_FILE", "best.pt")
LOCAL_WEIGHTS = Path(__file__).parent / "weights" / "best.pt"

st.set_page_config(page_title="PPE Detection · YOLO11n", page_icon="🦺", layout="wide")


@st.cache_resource(show_spinner="Loading fine-tuned YOLO11n model…")
def load_model():
    """Load the fine-tuned best.pt (never the original COCO yolo11n.pt)."""
    if LOCAL_WEIGHTS.exists():
        path = LOCAL_WEIGHTS
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, token=os.getenv("HF_TOKEN"))
    model = YOLO(str(path))
    if len(model.names) == 80:
        st.warning("The loaded model has 80 COCO classes — this looks like the original yolo11n.pt, not the fine-tuned best.pt.")
    return model, str(path)


def detect(model, image: Image.Image, conf: float, iou: float, imgsz: int):
    t0 = time.perf_counter()
    result = model.predict(image, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000
    annotated = Image.fromarray(result.plot(line_width=2)[:, :, ::-1])  # BGR -> RGB

    rows = []
    for box, cls, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        rows.append({"Class": model.names[int(cls)], "Confidence": round(float(score), 3),
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    detections = pd.DataFrame(rows, columns=["Class", "Confidence", "x1", "y1", "x2", "y2"])
    detections = detections.sort_values("Confidence", ascending=False).reset_index(drop=True)
    return annotated, detections, elapsed_ms


# ---------------- UI ----------------
st.title("🦺 Construction PPE Detection")
st.caption("YOLO11n (COCO-pretrained) fine-tuned on the Ultralytics Construction-PPE dataset · "
           "detects helmets, vests, gloves, boots, goggles, persons, forklifts and PPE violations.")

try:
    model, weights_path = load_model()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the model weights: {e}\n\nSet MODEL_REPO to your Hugging Face model repo "
             "or place best.pt in the weights/ folder.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("NMS IoU threshold", 0.1, 0.9, 0.45, 0.05)
    imgsz = st.select_slider("Inference image size", options=[320, 480, 640, 800, 960], value=640)
    st.divider()
    st.markdown("**Model:** fine-tuned `best.pt`")
    st.markdown(f"**Classes ({len(model.names)}):** " + ", ".join(model.names.values()))
    st.caption("Dataset: Ultralytics Construction-PPE (CC BY 4.0). Model: Ultralytics YOLO11 (AGPL-3.0).")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded is None:
    st.info("Upload a construction-site image to start.")
    st.stop()

image = Image.open(uploaded).convert("RGB")

with st.spinner("Detecting objects…"):
    annotated, detections, elapsed_ms = detect(model, image, conf, iou, imgsz)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Original image")
    st.image(image, use_container_width=True)
with col2:
    st.subheader("Detections")
    st.image(annotated, use_container_width=True)

m1, m2, m3 = st.columns(3)
m1.metric("Total objects detected", len(detections))
m2.metric("Distinct classes", detections["Class"].nunique() if len(detections) else 0)
m3.metric("Inference time", f"{elapsed_ms:.0f} ms")

violations = [c for c in detections["Class"] if c.lower().startswith("no_")]
if violations:
    st.warning("⚠️ PPE violations detected: " + ", ".join(f"{k} × {v}" for k, v in Counter(violations).items()))

if len(detections):
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Detected objects (label, confidence, box)")
        st.dataframe(detections, use_container_width=True, hide_index=True)
    with right:
        st.subheader("Count per class")
        counts = detections["Class"].value_counts().rename_axis("Class").reset_index(name="Count")
        st.dataframe(counts, use_container_width=True, hide_index=True)
else:
    st.info("No objects found above the confidence threshold. Try lowering it in the sidebar.")

buf = io.BytesIO()
annotated.save(buf, format="PNG")
stem = Path(uploaded.name).stem
st.download_button("⬇️ Download result image", buf.getvalue(), file_name=f"{stem}_detections.png", mime="image/png")
if len(detections):
    st.download_button("⬇️ Download detections (CSV)", detections.to_csv(index=False).encode(),
                       file_name=f"{stem}_detections.csv", mime="text/csv")
