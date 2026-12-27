"""Educational sign-classification UI."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from PIL import Image, UnidentifiedImageError
from src.config import DEFAULT_THRESHOLD, TRAINED_MODEL
from src.models import load_classifier
from src.predict import classify
from src.simulation import describe

st.set_page_config(page_title="RoboCar | Traffic Sign AI", layout="wide", page_icon="🚦")
st.title("RoboCar — Traffic Sign AI")
st.caption("GTSRB · 43 classes · CNN · single-sign classification")
st.warning("Educational demo only. Not a road-sign detector or a driving-control system.")

@st.cache_resource
def get_model(path, version):
    return load_classifier(path)

with st.sidebar:
    st.header("Inference settings")
    options = ["Original archive"] + (["Retrained CNN"] if TRAINED_MODEL.is_file() else [])
    choice = st.selectbox("Model", options)
    threshold = st.slider("Minimum model score", 0.0, 1.0, DEFAULT_THRESHOLD, 0.05)
    st.caption("Scores are not calibrated probabilities of real-world correctness.")

tab_image, tab_cam = st.tabs(["Upload image", "Camera snapshot"])
with tab_image:
    uploaded = st.file_uploader("Upload an image cropped around one traffic sign", type=["png","jpg","jpeg"])
with tab_cam:
    captured = st.camera_input("Center a single sign and capture a picture")
source = st.radio("Input source", ["Upload", "Camera"], horizontal=True)
item = uploaded if source == "Upload" else captured
if item:
    try:
        with Image.open(item) as raw:
            image = raw.convert("RGB")
        left, right = st.columns([1, 1])
        with left:
            st.image(image, caption="Input image", use_container_width=True)
        with right:
            path = TRAINED_MODEL if choice == "Retrained CNN" else None
            version = path.stat().st_mtime_ns if path else 0
            result = classify(get_model(path, version), image, threshold)
            top = result["top3"][0]
            st.subheader(top["label"] if result["accepted"] else "Uncertain prediction")
            st.metric("Highest model score", f"{top['score']:.1%}")
            for entry in result["top3"]:
                st.progress(entry["score"], text=f"{entry['label']} · {entry['score']:.1%}")
            st.subheader("Simulated scenario")
            st.info(describe(result))
    except (OSError, ValueError, UnidentifiedImageError) as e:
        st.error(str(e))
