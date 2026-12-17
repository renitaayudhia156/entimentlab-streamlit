# SentimentLab — Streamlit

Aplikasi dashboard dark-mode untuk Final Project klasifikasi sentimen ulasan e-commerce Bahasa Indonesia.

## Fitur
- Dashboard ringkasan hasil eksperimen.
- Prediksi teks dengan baseline TF-IDF + Logistic Regression (setelah model baseline dilatih/ditambahkan).
- Opsional inferensi melalui Hugging Face Inference API (bergantung pada dukungan provider dan akses model).
- Upload CSV, pelatihan baseline, evaluasi sederhana, dan unduh prediksi.
- Perbandingan metrik, F1 per kelas, dan confusion matrix berdasarkan laporan.

## Menjalankan lokal
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Format CSV
Kolom minimal:
- `review` atau kolom teks lain yang dipilih di aplikasi
- `sentiment` atau kolom label lain yang dipilih (Positive/Negative/Neutral; menerima padanan Indonesia)

## Deployment Streamlit Community Cloud
1. Ekstrak ZIP ini.
2. Buat repository GitHub baru dan unggah seluruh isi folder.
3. Buka https://share.streamlit.io/ dan login dengan GitHub.
4. Pilih **Create app**, pilih repository, branch, dan file utama `app.py`.
5. Klik **Deploy**. Tunggu proses build selesai.
6. Setelah aktif, gunakan URL aplikasi yang diberikan Streamlit.

## Hugging Face API (opsional)
Untuk menggunakan menu prediksi Gemma via API:
- Pastikan akun/token memiliki izin dan akses ke model yang dituju.
- Periksa apakah model tersedia melalui provider Inference API untuk akun/region Anda.
- Untuk lokal, set environment variable `HF_TOKEN` dan `HF_MODEL_ID`.
- Untuk Streamlit Cloud, simpan token pada App > Settings > Secrets:
```toml
HF_TOKEN = "hf_xxxxxxxxx"
HF_MODEL_ID = "google/gemma-3-4b-it"
```
Jangan commit token ke GitHub. Ketersediaan endpoint dan format respons dapat berubah; bila endpoint tidak mendukung model, fitur ini akan gagal dengan pesan error.

## Batasan penting
- Metrik pada halaman perbandingan adalah hasil eksperimen yang dicatat pada laporan, bukan hasil training yang dilakukan oleh web.
- CSV yang diunggah untuk melatih baseline dievaluasi dengan split acak 80:20. Hasil ini tidak boleh disamakan dengan hasil eksperimen utama yang memakai pembagian stratified 80:10:10 dan test set tetap.
- Paket ini tidak memuat dataset penelitian, checkpoint Gemma, atau adapter LoRA karena file-file tersebut belum disertakan. Prediksi LoRA secara langsung memerlukan adapter dan lingkungan inferensi khusus.
- Streamlit Community Cloud umumnya tidak menyediakan GPU untuk menjalankan Gemma 3 4B IT secara lokal. Gunakan endpoint eksternal yang benar-benar tersedia atau jalankan model di server GPU terpisah.
