# ==========================================================
# FILE NAME: garbage_classifier_app.py
# DESCRIPTION: Streamlit app for garbage image classification
# ==========================================================

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ==============================
# 1. LOAD TRAINED MODEL
# ==============================
MODEL_PATH = r"C:\Users\vishn\OneDrive\Desktop\archive\artifacts\final_cnn_model.keras"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("❌ Model file not found! Please check the path.")
        st.stop()
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# ==============================
# 2. CLASS NAMES (From Training)
# ==============================
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
IMG_SIZE = (128, 128)

# ==============================
# 3. STREAMLIT UI
# ==============================
st.set_page_config(page_title="Garbage Classification App", layout="centered")
st.title("♻️ Garbage Classification App")
st.write("Upload an image to classify it into **waste categories** using a CNN model.")

# Upload image
uploaded_file = st.file_uploader("📤 Upload Garbage Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    img = image.resize(IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Predict
    predictions = model.predict(img_array)
    confidence = np.max(predictions)
    predicted_class = CLASS_NAMES[np.argmax(predictions)]

    # Show prediction
    st.success(f"**Predicted Category:** {predicted_class}")
    st.info(f"**Confidence Score:** {confidence*100:.2f}%")

    # Show probabilities
    st.subheader("🔎 Prediction Probabilities")
    prob_dict = {CLASS_NAMES[i]: float(predictions[0][i]) for i in range(len(CLASS_NAMES))}
    st.bar_chart(prob_dict)

# ==============================
# 4. FOOTER
# ==============================
st.markdown("---")
st.markdown("**Developed by:** Harisankar M 🧠 | Using TensorFlow + Streamlit")
