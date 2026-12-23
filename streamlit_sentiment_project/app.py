# ============================================================
# SENTIMENTLAB
# E-COMMERCE SENTIMENT ANALYSIS
# ============================================================

import os
import re
import time
from functools import partial
from pathlib import Path

import joblib
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)
from sklearn.model_selection import train_test_split


# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================

st.set_page_config(
    page_title="SentimentLab | E-Commerce Analytics",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"
ARTIFACT_DIR = BASE_DIR / "artifacts"

BANNER_PATH = ASSET_DIR / "dashboard_banner.png"
ARTIFACT_PATH = ARTIFACT_DIR / "baseline_pipeline.joblib"

ASSET_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["Positive", "Negative", "Neutral"]

# Gaya grafik coklat krem (juga berlaku untuk template "plotly_dark")
pio.templates["plotly_dark"] = go.layout.Template(layout=dict(
    font=dict(color="#4A3022", family="Nunito, sans-serif"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    colorway=["#6F4A32", "#C89F72", "#8A8B5C"],
    xaxis=dict(gridcolor="#E5D5BA"),
    yaxis=dict(gridcolor="#E5D5BA")
))
st.plotly_chart = partial(st.plotly_chart, theme=None)


# ============================================================
# 2. DATA HASIL EKSPERIMEN
# ============================================================
# CATATAN:
# Angka berikut mengikuti data yang terdapat pada kode awal.
# Sesuaikan kembali dengan hasil eksperimen Colab yang sebenarnya.

MODEL_RESULTS = pd.DataFrame([
    {
        "Model": "TF-IDF + Logistic Regression",
        "Precision macro": 0.9499,
        "Recall macro": 0.9542,
        "Macro-F1": 0.9519,
        "Accuracy": 0.9500,
        "Training (detik)": 0.07,
        "Inferensi 200 sampel (detik)": 0.004
    },
    {
        "Model": "Gemma 3 4B IT Zero-Shot",
        "Precision macro": 0.9622,
        "Recall macro": 0.9485,
        "Macro-F1": 0.9547,
        "Accuracy": 0.9600,
        "Training (detik)": 0.0,
        "Inferensi 200 sampel (detik)": 51.63
    },
    {
        "Model": "Gemma 3 4B IT + LoRA",
        "Precision macro": 0.9628,
        "Recall macro": 0.9707,
        "Macro-F1": 0.9664,
        "Accuracy": 0.9700,
        "Training (detik)": 1882.9,
        "Inferensi 200 sampel (detik)": 59.64
    }
])


F1_CLASS = pd.DataFrame([
    {"Model": "TF-IDF + Logistic Regression",
     "Positive": 0.9448, "Negative": 0.9500, "Neutral": 0.9610},
    {"Model": "Gemma 3 4B IT Zero-Shot",
     "Positive": 0.9756, "Negative": 0.9571, "Neutral": 0.9315},
    {"Model": "Gemma 3 4B IT + LoRA",
     "Positive": 0.9693, "Negative": 0.9811, "Neutral": 0.9487}
])


CM = {
    "TF-IDF + Logistic Regression": np.array([
        [77, 3, 1],
        [4, 76, 1],
        [1, 0, 37]
    ]),
    "Gemma 3 4B IT Zero-Shot": np.array([
        [80, 1, 0],
        [2, 78, 1],
        [1, 3, 34]
    ]),
    "Gemma 3 4B IT + LoRA": np.array([
        [79, 0, 2],
        [2, 78, 1],
        [1, 0, 37]
    ])
}


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Caveat:wght@600&family=Nunito:wght@400;600;700&family=Young+Serif&display=swap');

.stApp {
    background-color: #F6EEDF;
    background-image: radial-gradient(#D9C6A8 1px, transparent 1px);
    background-size: 22px 22px;
    color: #4A3022;
    font-family: 'Nunito', sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #E9D9BE; border-right: 2px dashed #9C7A5B; }

h1, h2, h3, h4 {
    font-family: 'Young Serif', Georgia, serif !important;
    color: #4A3022 !important;
}
h1 { text-decoration: underline wavy #C89F72 2px; text-underline-offset: 10px; }
p, label, [data-testid="stWidgetLabel"] p { color: #5C4333; }

[data-testid="stMetric"] {
    background: #FFF9EE;
    border: 1.5px solid #8B6347;
    border-radius: 18px 6px 16px 8px;
    box-shadow: 4px 4px 0 #D4BA94;
    padding: 16px;
}
[data-testid="stMetricLabel"] p { color: #8C6A52; }
[data-testid="stMetricValue"] { color: #6F4A32; font-family: 'Young Serif', serif; }

[data-testid="stPlotlyChart"] {
    background: #FFF9EE;
    border: 1.5px dashed #B08D6A;
    border-radius: 12px;
}

div[data-baseweb="select"] > div { background: #FFF9EE; color: #4A3022; }
div[data-baseweb="popover"] ul { background: #FFF9EE; }
div[data-baseweb="popover"] li { color: #4A3022; }

div.stButton > button {
    background: #6F4A32;
    border: 1.5px solid #4A3022;
    border-radius: 14px 6px 14px 6px;
    box-shadow: 3px 3px 0 #C89F72;
    font-weight: 700;
}
div.stButton > button, div.stButton > button p { color: #FFF9EE; }
div.stButton > button:hover { background: #573825; border-color: #4A3022; }

.small-muted { color: #8C6A52; font-size: 0.9rem; }
.section-card {
    background: #FFF9EE;
    border: 1.5px dashed #B08D6A;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
}

.papan {
    position: relative;
    background: #FFF9EE;
    border: 1.5px solid #8B6347;
    border-radius: 6px;
    box-shadow: 7px 7px 0 #D4BA94;
    padding: 38px 34px;
    margin: 18px 0 28px;
}
.papan::before {
    content: "";
    position: absolute;
    top: -13px;
    left: 42%;
    width: 120px;
    height: 26px;
    background: rgba(200,159,114,.65);
    transform: rotate(-3deg);
}
.papan .judul { font: 34px/1.3 'Young Serif', Georgia, serif; color: #4A3022; }
.papan .tulisan { font: 26px 'Caveat', cursive; color: #A8553A; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. FUNGSI PENDUKUNG
# ============================================================

def normalize_label(value):
    text = str(value).strip().lower()
    aliases = {
        "positive": "Positive", "positif": "Positive", "pos": "Positive",
        "negative": "Negative", "negatif": "Negative", "neg": "Negative",
        "neutral": "Neutral", "netral": "Neutral", "neu": "Neutral"
    }
    return aliases.get(text)


def make_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 1),
            sublinear_tf=True,
            max_features=100000
        )),
        ("clf", LogisticRegression(
            C=10,
            class_weight="balanced",
            max_iter=2000
        ))
    ])


def load_baseline_model():
    if ARTIFACT_PATH.exists():
        try:
            return joblib.load(ARTIFACT_PATH)
        except Exception as exc:
            st.error(f"Gagal membaca model: {exc}")
    return None


def show_header():
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:15px;">
        <div style="font-size:30px;">☕</div>
        <div>
            <div style="color:#4A3022;font:23px 'Young Serif',serif;">SentimentLab</div>
            <div style="color:#8C6A52;font-size:13px;">Catatan rasa dari ulasan belanja</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def hf_inference(review_text, token, model_id):
    url = (
        "https://router.huggingface.co/"
        f"hf-inference/models/{model_id}"
    )

    prompt = (
        "Classify the sentiment of this Indonesian "
        "e-commerce review into exactly one label: "
        "Positive, Negative, or Neutral. "
        "Return only the label. "
        "Review: " + review_text
    )

    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {token}"},
        json={"inputs": prompt, "options": {"wait_for_model": True}},
        timeout=90
    )
    response.raise_for_status()
    data = response.json()

    if isinstance(data, list) and data:
        answer = data[0].get("generated_text", str(data[0]))
    elif isinstance(data, dict):
        answer = data.get("generated_text", str(data))
    else:
        answer = str(data)

    matches = re.findall(
        r"\bpositive\b|\bnegative\b|\bneutral\b|"
        r"\bpositif\b|\bnegatif\b|\bnetral\b",
        answer,
        flags=re.IGNORECASE
    )

    for word in matches:
        label = normalize_label(word)
        if label:
            return label

    return "Output tidak valid"


def show_confusion_matrix(cm):
    fig = px.imshow(
        cm,
        x=LABELS,
        y=LABELS,
        text_auto=True,
        color_continuous_scale=["#F7F0E3", "#C89F72", "#6F4A32"],
        labels={"x": "Prediksi", "y": "Aktual", "color": "Jumlah"},
        template="plotly_dark"
    )
    st.plotly_chart(fig, use_container_width=True)


def show_bar(metric):
    fig = px.bar(
        MODEL_RESULTS.sort_values(metric, ascending=True),
        x=metric,
        y="Model",
        orientation="h",
        color="Model",
        text=metric,
        title=f"Perbandingan {metric}",
        template="plotly_dark"
    )
    fig.update_traces(
        texttemplate="%{text:.2%}",
        textposition="outside",
        cliponaxis=False
    )
    fig.update_layout(
        showlegend=False,
        xaxis=dict(range=[0, 1.08], tickformat=".0%"),
        yaxis_title=""
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# 5. SIDEBAR NAVIGASI
# ============================================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center;padding:10px 0;">
        <div style="font-size:42px;">☕</div>
        <div style="color:#4A3022;font:24px 'Young Serif',serif;">SentimentLab</div>
        <div style="color:#A8553A;font:20px 'Caveat',cursive;">catatan suara pembeli</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "Menu navigasi",
        [
            "Dashboard",
            "Prediksi Sentimen",
            "Pengujian Dataset",
            "Perbandingan Model",
            "Tentang & Panduan"
        ]
    )

    st.markdown("---")
    st.markdown("### 📒 Mcchine Learning")
    st.caption("1. TF-IDF + Logistic Regression")
    st.caption("2. Gemma 3 4B IT Zero-Shot")
    st.caption("3. Gemma 3 4B IT + LoRA")
    st.markdown("---")

    if ARTIFACT_PATH.exists():
        st.success("Model baseline tersedia.")
    else:
        st.warning("Model baseline belum dilatih.")

    st.caption("SentimentLab | Informatika")


show_header()


# ============================================================
# 6. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("Dashboard Analisis Sentimen")
    st.caption(
        "Pusat pemantauan hasil eksperimen klasifikasi "
        "sentimen ulasan e-commerce berbahasa Indonesia."
    )

    # Poster utama
    st.markdown("""
    <div class="papan">
        <div class="judul">Setiap ulasan punya cerita.</div>
        <p>Analisis dan perbandingan model untuk klasifikasi
        sentimen ulasan e-commerce Indonesia.</p>
        <div class="tulisan">dari keranjang belanja ke catatan kita 🛍️</div>
    </div>
    """, unsafe_allow_html=True)

    # Kartu statistik
    best_model = MODEL_RESULTS.loc[MODEL_RESULTS["Macro-F1"].idxmax()]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📁 Sampel Eksperimen", "2.000")
    col2.metric("🧺 Model Dibandingkan", str(len(MODEL_RESULTS)))
    col3.metric("🌟 Macro-F1 Terbaik", f"{best_model['Macro-F1']:.2%}")
    col4.metric("💌 Kategori Sentimen", str(len(LABELS)))

    st.markdown("---")

    # Performa model
    st.subheader("📈 Performa Model")
    left, right = st.columns([1.4, 1])

    with left:
        show_bar("Macro-F1")

    with right:
        metric_choice = st.selectbox(
            "Pilih Metrik Evaluasi",
            ["Accuracy", "Precision macro", "Recall macro", "Macro-F1"]
        )
        show_bar(metric_choice)

    st.markdown("---")

    # Distribusi sentimen
    st.subheader("🎯 Distribusi Sentimen Data Uji")

    selected_model = st.selectbox(
        "Pilih Model",
        list(CM.keys()),
        key="dashboard_cm_model"
    )

    distribution = pd.DataFrame({
        "Sentimen": LABELS,
        "Jumlah": CM[selected_model].sum(axis=1)
    })

    pie_col, info_col = st.columns([1.2, 1])

    with pie_col:
        fig_pie = px.pie(
            distribution,
            names="Sentimen",
            values="Jumlah",
            hole=0.58,
            color="Sentimen",
            color_discrete_map={
                "Positive": "#8A8B5C",
                "Negative": "#A8553A",
                "Neutral": "#C89F72"
            },
            title="Distribusi Label Aktual",
            template="plotly_dark"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with info_col:
        st.markdown("#### Ringkasan Kategori")
        total = int(distribution["Jumlah"].sum())

        for _, row in distribution.iterrows():
            count = int(row["Jumlah"])
            proportion = count / total if total > 0 else 0
            st.write(f"**{row['Sentimen']}**: {count} data")
            st.progress(proportion)
            st.caption(f"{proportion:.1%} dari data uji")

    st.caption(
        "Distribusi menggunakan jumlah label aktual "
        "pada confusion matrix model yang dipilih."
    )

    st.markdown("---")

    # F1-score per kelas
    st.subheader("📊 Analisis F1-Score Setiap Kelas")

    f1_long = F1_CLASS.melt(
        id_vars="Model",
        var_name="Kategori",
        value_name="F1-Score"
    )

    fig_f1 = px.bar(
        f1_long,
        x="Kategori",
        y="F1-Score",
        color="Model",
        barmode="group",
        text="F1-Score",
        title="Perbandingan F1-Score per Kategori Sentimen",
        template="plotly_dark"
    )
    fig_f1.update_traces(
        texttemplate="%{text:.2%}",
        textposition="outside",
        cliponaxis=False
    )
    fig_f1.update_layout(
        yaxis=dict(range=[0, 1.1], tickformat=".0%"),
        legend=dict(orientation="h", y=-0.2)
    )
    st.plotly_chart(fig_f1, use_container_width=True)



# ============================================================
# 7. PREDIKSI SENTIMEN
# ============================================================

elif page == "Prediksi Sentimen":

    st.title("Prediksi Sentimen")
    metode = st.radio(
        "Metode",
        ["TF-IDF + Logistic Regression", "Gemma Zero-Shot (Hugging Face)"],
        horizontal=True
    )
    ulasan = st.text_area("Tulis ulasan", placeholder="Barangnya bagus, pengiriman cepat")

    if metode.startswith("Gemma"):
        token = st.text_input("Token Hugging Face", type="password")
        model_id = st.text_input("ID model", "google/gemma-3-4b-it")

    if st.button("Prediksi sentimen"):
        if not ulasan.strip():
            st.warning("Isi ulasan terlebih dahulu.")
        elif metode.startswith("TF-IDF"):
            model = load_baseline_model()
            if model is None:
                st.warning("Latih model dulu di menu Pengujian Dataset.")
            else:
                hasil = normalize_label(model.predict([ulasan])[0])
                st.success(f"Sentimen: {hasil or 'tidak dikenali'}")
        elif not token:
            st.warning("Isi token Hugging Face.")
        else:
            try:
                st.success(f"Sentimen: {hf_inference(ulasan, token, model_id)}")
            except requests.RequestException as exc:
                st.error(f"Permintaan gagal: {exc}")


# ============================================================
# 8. PENGUJIAN DATASET
# ============================================================

elif page == "Pengujian Dataset":

    st.title("Pengujian Dataset")

    def baca_data(label_unggah, kunci):
        berkas = st.file_uploader(label_unggah, type="csv", key=kunci)
        if berkas is None:
            return None
        df = pd.read_csv(berkas)
        kolom_teks = st.selectbox("Kolom ulasan", df.columns, key=kunci + "_teks")
        kolom_label = st.selectbox(
            "Kolom label", df.columns,
            index=len(df.columns) - 1, key=kunci + "_label"
        )
        data = pd.DataFrame({
            "teks": df[kolom_teks].astype(str),
            "label": df[kolom_label].map(normalize_label)
        }).dropna()
        st.caption(f"{len(data)} baris siap dipakai.")
        return data

    st.subheader("Latih model")
    latih = baca_data("Unggah split_train.csv", "latih")

    if latih is not None and st.button("Latih model"):
        if latih["label"].nunique() < 2:
            st.error("Data latih butuh minimal dua kategori label. Periksa kolom label.")
        else:
            model = make_pipeline().fit(latih["teks"], latih["label"])
            joblib.dump(model, ARTIFACT_PATH)
            st.success("Model selesai dilatih dan disimpan.")

    st.subheader("Uji model")
    uji = baca_data("Unggah split_test.csv", "uji")

    if uji is not None and st.button("Uji model"):
        model = load_baseline_model()
        if model is None:
            st.warning("Latih model terlebih dahulu.")
        elif uji.empty:
            st.error("Tidak ada label yang dikenali. Periksa kolom label.")
        else:
            uji["prediksi"] = [normalize_label(p) for p in model.predict(uji["teks"])]
            st.metric("Accuracy", f"{accuracy_score(uji['label'], uji['prediksi']):.2%}")
            show_confusion_matrix(
                confusion_matrix(uji["label"], uji["prediksi"], labels=LABELS)
            )
            st.dataframe(uji, use_container_width=True)
            st.download_button(
                "Unduh hasil", uji.to_csv(index=False),
                "hasil_prediksi.csv", "text/csv"
            )


# ============================================================
# 9. PERBANDINGAN MODEL
# ============================================================

elif page == "Perbandingan Model":

    st.title("Perbandingan Model")
    st.dataframe(MODEL_RESULTS, hide_index=True, use_container_width=True)

    pilihan = st.selectbox(
        "Metrik",
        ["Macro-F1", "Accuracy", "Precision macro", "Recall macro"]
    )
    show_bar(pilihan)

    st.subheader("Confusion matrix")
    nama = st.selectbox("Model", list(CM.keys()))
    show_confusion_matrix(CM[nama])


# ============================================================
# 10. TENTANG & PANDUAN
# ============================================================

elif page == "Tentang & Panduan":

    st.title("Tentang & Panduan")
    st.write(
        "SentimentLab mengelompokkan ulasan e-commerce berbahasa Indonesia "
        "menjadi Positive, Negative, atau Neutral."
    )
    st.markdown("""
1. Buka **Pengujian Dataset**, unggah data latih, lalu latih model.
2. Unggah data uji untuk melihat hasil pengujian.
3. Buka **Prediksi Sentimen** untuk mencoba satu ulasan.
4. Buka **Perbandingan Model** untuk melihat hasil eksperimen.
""")
