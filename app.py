import streamlit as st
import pandas as pd
import joblib
from scipy.spatial.distance import cdist

st.set_page_config(page_title="Kluster Mutu Kopi Arabika", page_icon="☕")

paket = joblib.load("model_kopi.pkl")
FITUR = paket["fitur"]

st.title("☕ Pengelompokan Mutu Kopi Arabika")
st.write("Masukkan skor cita rasa kopi, lalu tekan tombol untuk melihat kelompoknya.")

nilai = {}
kolom = st.columns(2)
for i, f in enumerate(FITUR):
    nilai[f] = kolom[i % 2].slider(f, 5.0, 10.0, 7.5, 0.01)

if st.button("Tentukan Kelompok"):
    baru = paket["scaler"].transform(pd.DataFrame([nilai], columns=FITUR))
    metrik = "cityblock" if paket["metrik"] == "manhattan" else "euclidean"
    jarak = cdist(baru, paket["pusat"], metric=metrik)
    nama = paket["nama_kluster"][int(jarak.argmin())]
    st.success(f"Kopi ini masuk kelompok: {nama}")

    st.subheader("Perbandingan dengan rata-rata kelompok")
    banding = paket["profil"].T
    banding["Input Anda"] = pd.Series(nilai)
    st.dataframe(banding.round(2))
    st.bar_chart(banding, stack=False)

st.caption(f"Model: {paket['nama_model']}. Batas antar kelompok tidak tegas, jadi gunakan sebagai gambaran umum.")
