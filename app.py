import streamlit as st
import numpy as np
import json
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(
    page_title="Tomato Disease Detection",
    layout="centered"
)

MODEL_PATH = "models/tomato_mobilenetv2_final.h5"
KB_PATH = "knowledge_base/tomato_disease_kb.json"
IMAGE_SIZE = (224, 224)

# =========================================================
# LOAD MODEL & KNOWLEDGE BASE
# =========================================================
@st.cache_resource
def load_trained_model():
    return load_model(MODEL_PATH)

@st.cache_data
def load_knowledge_base():
    with open(KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

model = load_trained_model()
knowledge_base = load_knowledge_base()

# =========================================================
# 🔴 FIX UTAMA: SINKRONISASI JUMLAH KELAS
# =========================================================
num_model_classes = model.output_shape[-1]

# Ambil hanya sebanyak kelas yang dimiliki model
class_names = list(knowledge_base.keys())[:num_model_classes]

# =========================================================
# HELPER FUNCTION
# =========================================================
def preprocess_image(image):
    image = image.resize(IMAGE_SIZE)
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# =========================================================
# UI
# =========================================================
st.title("🍅 Tomato Leaf Disease Detection")
st.write(
    "Upload an image of a tomato leaf. "
    "The system will predict the disease using a deep learning model "
    "and provide information from the knowledge base."
)

uploaded_file = st.file_uploader(
    "Upload tomato leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Analyze"):
        with st.spinner("Analyzing image..."):
            processed_image = preprocess_image(image)
            predictions = model.predict(processed_image)[0]

            pred_index = int(np.argmax(predictions))
            pred_class = class_names[pred_index]
            confidence = float(predictions[pred_index])

            kb_info = knowledge_base[pred_class]

        # =================================================
        # OUTPUT
        # =================================================
        st.subheader("Prediction Result")
        st.write(f"**Disease:** {kb_info['name']}")
        st.write(f"**Confidence:** {confidence * 100:.2f}%")

        st.subheader("Disease Information")
        st.write(f"**Cause:** {kb_info['cause']}")
        st.write(f"**Symptoms:** {kb_info['symptoms']}")
        st.write(f"**Impact:** {kb_info['impact']}")

        st.subheader("Treatment & Prevention")
        st.write(f"**Treatment:** {kb_info['treatment']}")
        st.write(f"**Prevention:** {kb_info['prevention']}")

        # =================================================
        # DEBUG — BUKTI MODEL DIPAKAI
        # =================================================
        with st.expander("Model Output (Debug)"):
            for i, cls in enumerate(class_names):
                st.write(f"{cls}: {predictions[i] * 100:.2f}%")
