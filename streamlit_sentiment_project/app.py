
# ============================================================
# SENTIMENTLAB
# AI-POWERED E-COMMERCE SENTIMENT ANALYSIS
# ============================================================

import os
import re
import time
from pathlib import Path

import joblib
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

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
    page_icon="💬",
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
    {
        "Model": "TF-IDF + Logistic Regression",
        "Positive": 0.9448,
        "Negative": 0.9500,
        "Neutral": 0.9610
    },
    {
        "Model": "Gemma 3 4B IT Zero-Shot",
        "Positive": 0.9756,
        "Negative": 0.9571,
        "Neutral": 0.9315
    },
    {
        "Model": "Gemma 3 4B IT + LoRA",
        "Positive": 0.9693,
        "Negative": 0.9811,
        "Neutral": 0.9487
    }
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

.stApp {
    background:
        radial-gradient(
            circle at 10% 0%,
            #172554 0%,
            #0b1220 35%,
            #080d18 100%
        );
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background: #0b1220;
    border-right: 1px solid #263449;
}

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #14223a,
        #111c2e
    );
    border: 1px solid #263449;
    padding: 17px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

[data-testid="stMetricValue"] {
    color: #f8fafc;
}

h1, h2, h3 {
    color: #f8fafc;
}

p {
    color: #cbd5e1;
}

div.stButton > button {
    background: linear-gradient(
        90deg,
        #2563eb,
        #4f46e5
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 9px 18px;
    font-weight: 600;
}

div.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #1d4ed8,
        #4338ca
    );
    color: white;
    border: 1px solid #60a5fa;
}

.small-muted {
    color: #94a3b8;
    font-size: 0.9rem;
}

.section-card {
    background: #111c2e;
    border: 1px solid #263449;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. FUNGSI PENDUKUNG
# ============================================================

def normalize_label(value):

    text = str(value).strip().lower()

    aliases = {
        "positive": "Positive",
        "positif": "Positive",
        "pos": "Positive",

        "negative": "Negative",
        "negatif": "Negative",
        "neg": "Negative",

        "neutral": "Neutral",
        "netral": "Neutral",
        "neu": "Neutral"
    }

    return aliases.get(text)


def make_pipeline():

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 1),
                sublinear_tf=True,
                max_features=100000
            )
        ),
        (
            "clf",
            LogisticRegression(
                C=10,
                class_weight="balanced",
                max_iter=2000
            )
        )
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
    <div style="
        display:flex;
        align-items:center;
        gap:10px;
        margin-bottom:15px;
    ">
        <div style="font-size:30px;">💬</div>
        <div>
            <div style="
                color:white;
                font-size:23px;
                font-weight:800;
            ">
                SentimentLab
            </div>
            <div style="
                color:#94a3b8;
                font-size:12px;
            ">
                AI E-Commerce Sentiment Analytics
            </div>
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
        headers={
            "Authorization": f"Bearer {token}"
        },
        json={
            "inputs": prompt,
            "options": {
                "wait_for_model": True
            }
        },
        timeout=90
    )

    response.raise_for_status()

    data = response.json()

    if isinstance(data, list) and data:
        answer = data[0].get(
            "generated_text",
            str(data[0])
        )

    elif isinstance(data, dict):
        answer = data.get(
            "generated_text",
            str(data)
        )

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
        color_continuous_scale="Blues",
        labels={
            "x": "Prediksi",
            "y": "Aktual",
            "color": "Jumlah"
        },
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# 5. SIDEBAR NAVIGASI
# ============================================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center;padding:10px 0;">
        <div style="font-size:42px;">💬</div>
        <div style="
            color:white;
            font-size:24px;
            font-weight:800;
        ">
            SentimentLab
        </div>
        <div style="
            color:#94a3b8;
            font-size:11px;
        ">
            AI SENTIMENT ANALYTICS
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "MENU NAVIGASI",
        [
            "Dashboard",
            "Prediksi Sentimen",
            "Pengujian Dataset",
            "Perbandingan Model",
            "Tentang & Panduan"
        ]
    )

    st.markdown("---")

    st.markdown("### 🔬 Metode Penelitian")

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

    # --------------------------------------------------------
    # POSTER UTAMA
    # --------------------------------------------------------

    if BANNER_PATH.exists():

        st.image(
            str(BANNER_PATH),
            use_container_width=True
        )

    else:

        st.markdown("""
        <div style="
            background:linear-gradient(
                115deg,
                #10234b,
                #312e81,
                #075985
            );
            border:1px solid #334c83;
            border-radius:18px;
            padding:35px;
            margin:10px 0 22px 0;
        ">
            <div style="
                color:#93c5fd;
                font-size:13px;
                letter-spacing:2px;
                font-weight:700;
            ">
                AI-POWERED SENTIMENT ANALYTICS
            </div>

            <div style="
                color:white;
                font-size:34px;
                font-weight:800;
                margin-top:12px;
            ">
                Understand Opinions,<br>
                Drive Better Decisions.
            </div>

            <div style="
                color:#dbeafe;
                font-size:15px;
                margin-top:12px;
            ">
                Analisis dan perbandingan model AI untuk
                klasifikasi sentimen ulasan e-commerce Indonesia.
            </div>

            <div style="
                font-size:42px;
                margin-top:18px;
            ">
                🛒 💬 🤖 ⭐ 📈
            </div>
        </div>
        """, unsafe_allow_html=True)

    # --------------------------------------------------------
    # KARTU STATISTIK
    # --------------------------------------------------------

    best_model = MODEL_RESULTS.loc[
        MODEL_RESULTS["Macro-F1"].idxmax()
    ]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "📁 Sampel Eksperimen",
        "2.000"
    )

    col2.metric(
        "🤖 Model Dibandingkan",
        str(len(MODEL_RESULTS))
    )

    col3.metric(
        "🏆 Macro-F1 Terbaik",
        f"{best_model['Macro-F1']:.2%}"
    )

    col4.metric(
        "💬 Kategori Sentimen",
        str(len(LABELS))
    )

    st.markdown("---")

    # --------------------------------------------------------
    # PERFORMA MODEL
    # --------------------------------------------------------

    st.subheader("📈 Performa Model")

    left, right = st.columns([1.4, 1])

    with left:

        fig_macro = px.bar(
            MODEL_RESULTS.sort_values(
                "Macro-F1",
                ascending=True
            ),
            x="Macro-F1",
            y="Model",
            orientation="h",
            color="Model",
            text="Macro-F1",
            title="Perbandingan Macro-F1",
            template="plotly_dark"
        )

        fig_macro.update_traces(
            texttemplate="%{text:.2%}",
            textposition="outside",
            cliponaxis=False
        )

        fig_macro.update_layout(
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(
                range=[0, 1.08],
                tickformat=".0%"
            ),
            yaxis_title=""
        )

        st.plotly_chart(
            fig_macro,
            use_container_width=True
        )

    with right:

        metric_choice = st.selectbox(
            "Pilih Metrik Evaluasi",
            [
                "Accuracy",
                "Precision macro",
                "Recall macro",
                "Macro-F1"
            ]
        )

        fig_metric = px.bar(
            MODEL_RESULTS.sort_values(
                metric_choice,
                ascending=True
            ),
            x=metric_choice,
            y="Model",
            orientation="h",
            color="Model",
            text=metric_choice,
            title=f"Perbandingan {metric_choice}",
            template="plotly_dark"
        )

        fig_metric.update_traces(
            texttemplate="%{text:.2%}",
            textposition="outside",
            cliponaxis=False
        )

        fig_metric.update_layout(
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(
                range=[0, 1.08],
                tickformat=".0%"
            ),
            yaxis_title=""
        )

        st.plotly_chart(
            fig_metric,
            use_container_width=True
        )

    st.markdown("---")

    # --------------------------------------------------------
    # DISTRIBUSI SENTIMEN
    # --------------------------------------------------------

    st.subheader("🎯 Distribusi Sentimen Data Uji")

    selected_model = st.selectbox(
        "Pilih Model",
        list(CM.keys()),
        key="dashboard_cm_model"
    )

    selected_cm = CM[selected_model]

    distribution = pd.DataFrame({
        "Sentimen": LABELS,
        "Jumlah": selected_cm.sum(axis=1)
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
                "Positive": "#22c55e",
                "Negative": "#ef4444",
                "Neutral": "#3b82f6"
            },
            title="Distribusi Label Aktual",
            template="plotly_dark"
        )

        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )

    with info_col:

        st.markdown("#### Ringkasan Kategori")

        total = int(distribution["Jumlah"].sum())

        for _, row in distribution.iterrows():

            count = int(row["Jumlah"])

            proportion = (
                count / total
                if total > 0 else 0
            )

            st.write(
                f"**{row['Sentimen']}** — {count} data"
            )

            st.progress(proportion)

            st.caption(
                f"{proportion:.1%} dari data uji"
            )

    st.caption(
        "Distribusi menggunakan jumlah label aktual "
        "pada confusion matrix model yang dipilih."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # F1 SCORE PER KELAS
    # --------------------------------------------------------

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
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(
            range=[0, 1.12],
            tickformat=".0%"
        ),
        xaxis_title=""
    )

    st.plotly_chart(
        fig_f1,
        use_container_width=True
    )

    st.markdown("---")

    # --------------------------------------------------------
    # BEST MODEL
    # --------------------------------------------------------

    st.subheader("🏆 Model dengan Performa Terbaik")

    best_col, detail_col = st.columns([1, 2])

    with best_col:

        st.markdown(
            f"""
            <div style="
                background:linear-gradient(
                    140deg,
                    #064e3b,
                    #065f46
                );
                border:1px solid #10b981;
                border-radius:16px;
                padding:25px;
                text-align:center;
                min-height:190px;
            ">
                <div style="font-size:48px;">🏆</div>

                <div style="
                    font-size:22px;
                    color:white;
                    font-weight:800;
                ">
                    BEST MODEL
                </div>

                <div style="
                    font-size:15px;
                    color:#a7f3d0;
                    margin-top:10px;
                ">
                    {best_model['Model']}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with detail_col:

        c1, c2 = st.columns(2)

        c1.metric(
            "Macro-F1",
            f"{best_model['Macro-F1']:.4f}"
        )

        c2.metric(
            "Accuracy",
            f"{best_model['Accuracy']:.4f}"
        )

        c3, c4 = st.columns(2)

        c3.metric(
            "Precision Macro",
            f"{best_model['Precision macro']:.4f}"
        )

        c4.metric(
            "Recall Macro",
            f"{best_model['Recall macro']:.4f}"
        )

    st.markdown("---")

    # --------------------------------------------------------
    # RIWAYAT PREDIKSI
    # --------------------------------------------------------

    st.subheader("📝 Riwayat Prediksi Baseline")

    if "test_data" in st.session_state:

        st.dataframe(
            st.session_state["test_data"].tail(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Riwayat prediksi belum tersedia. "
            "Jalankan pengujian dataset terlebih dahulu."
        )

    # --------------------------------------------------------
    # INSIGHT PENELITIAN
    # --------------------------------------------------------

    st.markdown(
        f"""
        <div style="
            background:linear-gradient(
                100deg,
                #172554,
                #1e3a8a
            );
            border:1px solid #3b82f6;
            border-radius:15px;
            padding:22px;
            margin-top:15px;
        ">
            <div style="
                font-size:19px;
                color:#fbbf24;
                font-weight:800;
            ">
                💡 Insight Penelitian
            </div>

            <div style="
                color:#e0e7ff;
                margin-top:10px;
                line-height:1.7;
            ">
                Berdasarkan angka eksperimen yang dimasukkan ke aplikasi,
                <b>{best_model['Model']}</b> memperoleh nilai Macro-F1
                tertinggi sebesar
                <b>{best_model['Macro-F1']:.4f}</b>
                di antara model yang dibandingkan.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "Pastikan metrik dan confusion matrix sudah sesuai "
        "dengan hasil eksperimen Colab."
    )


# ============================================================
# 7. PREDIKSI SENTIMEN
# ============================================================

elif page == "Prediksi Sentimen":

    st.title("🔍 Prediksi Sentimen Ulasan")

    st.write(
        "Masukkan teks ulasan untuk mengetahui "
        "kategori sentimennya."
    )

    model_choice = st.selectbox(
        "Pilih Mesin Prediksi",
        [
            "TF-IDF + Logistic Regression (Model Lokal)",
            "Gemma melalui Hugging Face API"
        ]
    )

    review = st.text_area(
        "Teks Ulasan",
        placeholder=(
            "Contoh: Barang bagus, pengiriman cepat "
            "dan penjual ramah..."
        ),
        height=140
    )

    # MODEL LOKAL

    if model_choice.startswith("TF-IDF"):

        model = load_baseline_model()

        if model is None:

            st.warning(
                "Model baseline belum tersedia. "
                "Latih model melalui menu Pengujian Dataset."
            )

        if st.button(
            "Analisis Sentimen",
            type="primary"
        ):

            if not review.strip():

                st.warning(
                    "Masukkan teks ulasan terlebih dahulu."
                )

            elif model is None:

                st.error(
                    "Model belum tersedia. "
                    "Latih model terlebih dahulu."
                )

            else:

                try:

                    start = time.perf_counter()

                    prediction = model.predict(
                        [review]
                    )[0]

                    elapsed = (
                        time.perf_counter() - start
                    )

                    st.success(
                        f"### Hasil Prediksi: {prediction}"
                    )

                    st.caption(
                        f"Waktu inferensi: {elapsed:.6f} detik"
                    )

                    st.session_state["last_prediction"] = {
                        "Ulasan": review,
                        "Prediksi": prediction,
                        "Waktu": elapsed
                    }

                except Exception as exc:

                    st.error(
                        f"Prediksi gagal: {exc}"
                    )

    # MODEL HUGGING FACE

    else:

        st.info(
            "Prediksi ini memerlukan token Hugging Face "
            "dan endpoint model yang mendukung inference."
        )

        token = st.text_input(
            "Hugging Face Token",
            type="password",
            value=os.getenv("HF_TOKEN", "")
        )

        model_id = st.text_input(
            "Model ID",
            value=os.getenv(
                "HF_MODEL_ID",
                "google/gemma-3-4b-it"
            )
        )

        if st.button(
            "Prediksi dengan API",
            type="primary"
        ):

            if not review.strip():

                st.warning(
                    "Masukkan teks ulasan terlebih dahulu."
                )

            elif not token:

                st.error(
                    "Masukkan token Hugging Face."
                )

            else:

                try:

                    with st.spinner(
                        "Memproses prediksi..."
                    ):

                        start = time.perf_counter()

                        prediction = hf_inference(
                            review,
                            token,
                            model_id
                        )

                        elapsed = (
                            time.perf_counter() - start
                        )

                    if prediction == "Output tidak valid":

                        st.warning(
                            "Model memberikan output "
                            "yang tidak dapat dikenali."
                        )

                    else:

                        st.success(
                            f"### Hasil Prediksi: {prediction}"
                        )

                    st.caption(
                        f"Waktu respons: {elapsed:.2f} detik"
                    )

                except requests.exceptions.HTTPError as exc:

                    detail = (
                        exc.response.text[:1000]
                        if exc.response is not None
                        else str(exc)
                    )

                    st.error(
                        f"Permintaan API gagal: {detail}"
                    )

                except Exception as exc:

                    st.error(
                        f"Terjadi kesalahan: {exc}"
                    )

        st.warning(
            "Endpoint Hugging Face harus mendukung "
            "text generation. Inferensi Gemma + LoRA "
            "belum diintegrasikan pada halaman ini."
        )


# ============================================================
# 8. PENGUJIAN DATASET
# ============================================================

elif page == "Pengujian Dataset":

    st.title("🧪 Pengujian Dataset")

    st.write(
        "Unggah dataset CSV untuk melatih dan "
        "mengevaluasi model baseline."
    )

    uploaded_file = st.file_uploader(
        "Unggah Dataset CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if df.empty:

                st.error(
                    "Dataset tidak memiliki data."
                )

                st.stop()

            st.markdown("### Preview Dataset")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            st.write(
                f"Jumlah data: {len(df):,}"
            )

            text_col = st.selectbox(
                "Pilih Kolom Teks Ulasan",
                list(df.columns)
            )

            possible_labels = [
                col for col in df.columns
                if str(col).lower() in [
                    "sentiment",
                    "label",
                    "sentimen",
                    "class",
                    "target"
                ]
            ]

            label_options = (
                ["-- Tidak ada label --"]
                + list(df.columns)
            )

            default_index = (
                list(df.columns).index(
                    possible_labels[0]
                ) + 1
                if possible_labels else 0
            )

            label_col = st.selectbox(
                "Pilih Kolom Label",
                label_options,
                index=default_index
            )

            # DATA BERLABEL

            if label_col != "-- Tidak ada label --":

                clean = df[
                    [text_col, label_col]
                ].dropna().copy()

                clean.columns = [
                    "text",
                    "label_raw"
                ]

                clean["text"] = (
                    clean["text"]
                    .astype(str)
                    .str.strip()
                )

                clean["label"] = (
                    clean["label_raw"]
                    .map(normalize_label)
                )

                clean = clean[
                    (clean["text"] != "")
                    & clean["label"].isin(LABELS)
                ].copy()

                st.markdown("### Distribusi Label")

                if clean.empty:

                    st.error(
                        "Tidak ditemukan label yang valid. "
                        "Gunakan Positive, Negative, Neutral "
                        "atau padanan Bahasa Indonesianya."
                    )

                else:

                    label_counts = (
                        clean["label"]
                        .value_counts()
                        .reindex(LABELS, fill_value=0)
                    )

                    fig_labels = px.pie(
                        values=label_counts.values,
                        names=label_counts.index,
                        hole=0.5,
                        title="Distribusi Label Dataset",
                        color=label_counts.index,
                        color_discrete_map={
                            "Positive": "#22c55e",
                            "Negative": "#ef4444",
                            "Neutral": "#3b82f6"
                        },
                        template="plotly_dark"
                    )

                    st.plotly_chart(
                        fig_labels,
                        use_container_width=True
                    )

                if st.button(
                    "Latih Baseline TF-IDF + Logistic Regression",
                    type="primary",
                    disabled=clean.empty
                ):

                    class_counts = (
                        clean["label"].value_counts()
                    )

                    if (
                        clean["text"].nunique() < 6
                        or clean["label"].nunique() < 2
                    ):

                        st.error(
                            "Data terlalu sedikit "
                            "atau hanya memiliki satu kelas."
                        )

                    elif class_counts.min() < 2:

                        st.error(
                            "Setiap kelas membutuhkan "
                            "minimal 2 sampel."
                        )

                    else:

                        try:

                            X_train, X_test, y_train, y_test = (
                                train_test_split(
                                    clean["text"],
                                    clean["label"],
                                    test_size=0.2,
                                    random_state=42,
                                    stratify=clean["label"]
                                )
                            )

                            pipeline = make_pipeline()

                            with st.spinner(
                                "Melatih model..."
                            ):

                                start = time.perf_counter()

                                pipeline.fit(
                                    X_train,
                                    y_train
                                )

                                train_time = (
                                    time.perf_counter() - start
                                )

                            predictions = pipeline.predict(
                                X_test
                            )

                            # SIMPAN MODEL

                            joblib.dump(
                                pipeline,
                                ARTIFACT_PATH
                            )

                            st.session_state[
                                "trained_pipeline"
                            ] = pipeline

                            report = classification_report(
                                y_test,
                                predictions,
                                labels=LABELS,
                                output_dict=True,
                                zero_division=0
                            )

                            st.session_state[
                                "eval_report"
                            ] = report

                            st.session_state[
                                "eval_cm"
                            ] = confusion_matrix(
                                y_test,
                                predictions,
                                labels=LABELS
                            )

                            st.session_state[
                                "train_time"
                            ] = train_time

                            st.session_state[
                                "test_data"
                            ] = pd.DataFrame({
                                "text": X_test.values,
                                "label_aktual": y_test.values,
                                "prediksi": predictions
                            })

                            st.session_state[
                                "eval_accuracy"
                            ] = accuracy_score(
                                y_test,
                                predictions
                            )

                            st.success(
                                "Pelatihan berhasil! "
                                "Model telah disimpan."
                            )

                            st.metric(
                                "Waktu Training",
                                f"{train_time:.3f} detik"
                            )

                            st.metric(
                                "Accuracy",
                                f"{accuracy_score(y_test, predictions):.4f}"
                            )

                        except Exception as exc:

                            st.error(
                                f"Pelatihan gagal: {exc}"
                            )

                # HASIL EVALUASI

                if "eval_report" in st.session_state:

                    st.markdown("---")
                    st.markdown("### Hasil Evaluasi")

                    report = st.session_state[
                        "eval_report"
                    ]

                    st.dataframe(
                        pd.DataFrame(report).transpose(),
                        use_container_width=True
                    )

                    st.markdown("### Confusion Matrix")

                    show_confusion_matrix(
                        st.session_state["eval_cm"]
                    )

                    st.download_button(
                        "Unduh Model (.joblib)",
                        data=ARTIFACT_PATH.read_bytes(),
                        file_name="baseline_pipeline.joblib",
                        mime="application/octet-stream"
                    )

                    st.download_button(
                        "Unduh Hasil Prediksi (.csv)",
                        data=st.session_state[
                            "test_data"
                        ].to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="hasil_prediksi.csv",
                        mime="text/csv"
                    )

            # DATA TANPA LABEL

            else:

                model = st.session_state.get(
                    "trained_pipeline"
                )

                if model is None:
                    model = load_baseline_model()

                if model is None:

                    st.warning(
                        "Latih model terlebih dahulu "
                        "menggunakan dataset berlabel."
                    )

                elif st.button(
                    "Prediksi Seluruh Baris"
                ):

                    output_df = df.copy()

                    output_df[
                        "prediksi_sentimen"
                    ] = model.predict(
                        output_df[text_col]
                        .fillna("")
                        .astype(str)
                    )

                    st.dataframe(
                        output_df,
                        use_container_width=True
                    )

                    st.download_button(
                        "Unduh Hasil Klasifikasi",
                        data=output_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="hasil_klasifikasi.csv",
                        mime="text/csv"
                    )

        except Exception as exc:

            st.error(
                f"Dataset gagal diproses: {exc}"
            )


# ============================================================
# 9. PERBANDINGAN MODEL
# ============================================================

elif page == "Perbandingan Model":

    st.title("📊 Perbandingan Model")

    st.write(
        "Perbandingan performa model berdasarkan "
        "hasil eksperimen penelitian."
    )

    st.dataframe(
        MODEL_RESULTS.style.format({
            "Precision macro": "{:.4f}",
            "Recall macro": "{:.4f}",
            "Macro-F1": "{:.4f}",
            "Accuracy": "{:.4f}",
            "Training (detik)": "{:.2f}",
            "Inferensi 200 sampel (detik)": "{:.3f}"
        }),
        use_container_width=True
    )

    best = MODEL_RESULTS.loc[
        MODEL_RESULTS["Macro-F1"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Macro-F1 Terbaik",
        f"{best['Macro-F1']:.4f}"
    )

    col2.metric(
        "Accuracy Terbaik",
        f"{best['Accuracy']:.4f}"
    )

    col3.metric(
        "Waktu Training LoRA",
        f"{MODEL_RESULTS.iloc[2]['Training (detik)'] / 60:.1f} menit"
    )

    st.markdown("---")

    st.subheader("Perbandingan Metrik")

    metrics_long = MODEL_RESULTS.melt(
        id_vars="Model",
        value_vars=[
            "Accuracy",
            "Macro-F1",
            "Precision macro",
            "Recall macro"
        ],
        var_name="Metrik",
        value_name="Nilai"
    )

    fig = px.bar(
        metrics_long,
        x="Model",
        y="Nilai",
        color="Metrik",
        barmode="group",
        text_auto=".3f",
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(
            range=[0, 1.1]
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("F1-Score Setiap Kelas")

    f1_long = F1_CLASS.melt(
        id_vars="Model",
        var_name="Kelas",
        value_name="F1-Score"
    )

    fig2 = px.bar(
        f1_long,
        x="Kelas",
        y="F1-Score",
        color="Model",
        barmode="group",
        text_auto=".4f",
        template="plotly_dark"
    )

    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(
            range=[0, 1.1]
        )
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Confusion Matrix")

    selected_model = st.selectbox(
        "Pilih Model",
        list(CM.keys())
    )

    show_confusion_matrix(
        CM[selected_model]
    )

    st.download_button(
        "Unduh Hasil Eksperimen CSV",
        data=MODEL_RESULTS.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="hasil_perbandingan_model.csv",
        mime="text/csv"
    )

    st.caption(
        "Pastikan angka hasil eksperimen sesuai "
        "dengan hasil pengujian penelitian."
    )


# ============================================================
# 10. TENTANG DAN PANDUAN
# ============================================================

elif page == "Tentang & Panduan":

    st.title("ℹ️ Tentang SentimentLab")

    st.markdown("""
    <div style="
        background:linear-gradient(120deg,#172554,#312e81);
        border-radius:16px;
        padding:25px;
        border:1px solid #334155;
    ">
        <h2 style="color:white;">
            SentimentLab
        </h2>

        <p style="color:#c7d2fe;">
            Platform analisis sentimen berbasis machine learning
            dan large language model untuk mengklasifikasikan
            ulasan e-commerce berbahasa Indonesia.
        </p>

        <div style="font-size:35px;">
            🤖 💬 🛒 📊
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Kategori Sentimen")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.success("😊 Positive")
        st.caption(
            "Ulasan yang menunjukkan kepuasan "
            "atau penilaian positif."
        )

    with col2:
        st.error("😠 Negative")
        st.caption(
            "Ulasan yang menunjukkan keluhan "
            "atau penilaian negatif."
        )

    with col3:
        st.info("😐 Neutral")
        st.caption(
            "Ulasan yang bersifat informatif "
            "atau tidak menunjukkan kecenderungan sentimen."
        )

    st.markdown("---")

    st.markdown("### Metode Penelitian")

    st.markdown("""
    **1. TF-IDF + Logistic Regression**

    Digunakan sebagai model pembanding berbasis machine learning.

    **2. Gemma 3 4B IT Zero-Shot Prompting**

    Mengklasifikasikan sentimen menggunakan instruksi tanpa
    pelatihan khusus pada dataset penelitian.

    **3. Gemma 3 4B IT + LoRA Fine-Tuning**

    Mengadaptasi model bahasa menggunakan pendekatan
    Low-Rank Adaptation.
    """)

    st.markdown("---")

    st.markdown("### Panduan Penggunaan")

    st.markdown("""
    1. Buka menu **Pengujian Dataset**.
    2. Unggah dataset dalam format CSV.
    3. Tentukan kolom teks dan label.
    4. Latih model baseline.
    5. Buka menu **Prediksi Sentimen**.
    6. Masukkan teks ulasan.
    7. Jalankan prediksi.
    8. Buka menu **Dashboard** untuk melihat ringkasan.
    """)

    st.markdown("---")

    st.markdown("### Contoh Format Dataset")

    example = pd.DataFrame({
        "review": [
            "Barang bagus dan pengiriman cepat",
            "Barang rusak dan mengecewakan",
            "Produk sudah diterima"
        ],
        "sentiment": [
            "Positive",
            "Negative",
            "Neutral"
        ]
    })

    st.dataframe(
        example,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Informasi Model")

    if ARTIFACT_PATH.exists():

        st.success(
            "Model baseline sudah tersedia."
        )

    else:

        st.warning(
            "Model baseline belum dilatih."
        )


# ============================================================
# 11. FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="
    text-align:center;
    color:#94a3b8;
    padding:15px;
">
    <div style="
        font-size:18px;
        font-weight:700;
        color:#cbd5e1;
    ">
        💬 SentimentLab
    </div>

    <div style="font-size:12px;margin-top:5px;">
        E-Commerce Sentiment Analysis
    </div>

    <div style="font-size:11px;margin-top:5px;">
        Final Project Pembelajaran Mesin
    </div>
</div>
""", unsafe_allow_html=True)
