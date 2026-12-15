import streamlit as st
import tensorflow as tf
import joblib
import json
import numpy as np
import pandas as pd

# Memuat model dan preprocessing
model = tf.keras.models.load_model("breast_cancer_ann.keras")
scaler = joblib.load("scaler.pkl")

with open("features.json", "r") as file:
    features = json.load(file)

# Tampilan aplikasi
st.set_page_config(
    page_title="Klasifikasi Kanker Payudara",
    page_icon="🩺"
)

st.title("Klasifikasi Kanker Payudara")
st.write(
    "Aplikasi klasifikasi tumor payudara menggunakan "
    "Artificial Neural Network (ANN)."
)

st.subheader("Masukkan Karakteristik Tumor")

input_values = {}

# Membuat input berdasarkan fitur yang digunakan model
for feature_name in features:
    input_values[feature_name] = st.number_input(
        feature_name,
        min_value=0.0,
        value=0.0,
        step=0.00000001,
        format="%.8f"
    )

# Tombol prediksi
if st.button("Prediksi"):
    input_data = pd.DataFrame([input_values])

    # Standardisasi menggunakan scaler yang sudah dilatih
    input_scaled = scaler.transform(input_data)

    # Melakukan prediksi
    prediction = model.predict(input_scaled, verbose=0)
    result = np.argmax(prediction, axis=1)[0]

    st.subheader("Hasil Prediksi")

    if result == 0:
        st.success("Hasil klasifikasi: Benign (Jinak)")
    else:
        st.error("Hasil klasifikasi: Malignant (Ganas)")

    st.caption(
        "Hasil ini merupakan prediksi model pembelajaran mesin, "
        "bukan diagnosis medis."
    )
