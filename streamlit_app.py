import streamlit as st
import numpy as np
import re
import string
import pickle

# ── Konfigurasi halaman ────────────────────────────────────────
st.set_page_config(
    page_title = "Deteksi Clickbait Berita",
    page_icon  = "🗞️",
    layout     = "centered"
)

# ── Preprocessing (sama dengan training) ──────────────────────
def preprocess_lstm(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ── Load model (cache supaya tidak reload tiap input) ─────────
@st.cache_resource
def load_model():
    from tensorflow.keras.models import load_model as keras_load
    model = keras_load("models/lstm_model.h5")
    with open("models/tokenizer_lstm.pkl", 'rb') as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

# ── Fungsi prediksi ───────────────────────────────────────────
def predict(headline, model, tokenizer, max_len=30):
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    clean = preprocess_lstm(headline)
    seq   = tokenizer.texts_to_sequences([clean])
    pad   = pad_sequences(seq, maxlen=max_len, padding='post', truncating='post')
    prob  = float(model.predict(pad, verbose=0)[0][0])
    pred  = 1 if prob >= 0.5 else 0
    return pred, prob

# ── Kata khas clickbait untuk analisis ────────────────────────
CLICKBAIT_WORDS = [
    'viral','heboh','mengejutkan','luar biasa','rahasia','ternyata',
    'simak','wajib','harus','inilah','beginilah','begini','terbukti',
    'bikin','syok','tercengang','terkejut','terkini','terhebat',
    'terpopuler','terbaik','terburuk','bahaya','ngeri','miris',
    'parah','hancur','gila','keren','mantap','wow',
    'tips','cara','fakta','alasan','manfaat','bocoran'
]

# ══════════════════════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════════════════════

st.title("🗞️ Deteksi Clickbait Berita Indonesia")
st.markdown(
    "Masukkan judul berita untuk mengecek apakah termasuk "
    "**clickbait** atau **bukan clickbait**."
)
st.divider()

# Load model
with st.spinner("Memuat model..."):
    try:
        model, tokenizer = load_model()
        model_loaded = True
    except Exception as e:
        st.error(f"❌ Gagal memuat model: {e}")
        model_loaded = False

if model_loaded:

    # ── Input ─────────────────────────────────────────────────
    headline = st.text_area(
        "✏️ Judul Berita",
        placeholder = "Contoh: VIRAL!! Ternyata Ini Rahasia yang Bikin Netizen Syok!",
        height      = 100
    )

    predict_btn = st.button("🔍 Deteksi", use_container_width=True, type="primary")

    # ── Prediksi ──────────────────────────────────────────────
    if predict_btn:
        if not headline.strip():
            st.warning("⚠️ Masukkan judul berita terlebih dahulu.")
        else:
            with st.spinner("Menganalisis..."):
                pred, prob = predict(headline, model, tokenizer)

            st.divider()

            # Hasil utama
            if pred == 1:
                st.error("## 🔴 CLICKBAIT")
                st.markdown(
                    "Judul ini **terindikasi clickbait** — menggunakan bahasa "
                    "yang sensasional atau menyembunyikan informasi penting."
                )
            else:
                st.success("## 🟢 Bukan Clickbait")
                st.markdown(
                    "Judul ini **tidak terindikasi clickbait** — "
                    "menggunakan bahasa yang informatif dan lugas."
                )

            # Probabilitas
            col1, col2 = st.columns(2)
            col1.metric("Probabilitas Clickbait",     f"{prob:.1%}")
            col2.metric("Probabilitas Non-Clickbait", f"{1-prob:.1%}")

            # Progress bar
            st.progress(prob)
            st.caption(f"Model: **LSTM** | Threshold: 0.5")

    # ── Analisis ciri clickbait ────────────────────────────────
    if headline.strip():
        with st.expander("🔎 Analisis Ciri Clickbait pada Judul Ini"):
            col1, col2, col3 = st.columns(3)
            col1.metric("Tanda Seru (!)",   headline.count('!'))
            col2.metric("Tanda Tanya (?)",  headline.count('?'))
            col3.metric("Kata Hiperbola",
                        sum(1 for w in CLICKBAIT_WORDS
                            if re.search(r'\b' + w + r'\b', headline.lower())))

            col4, col5, col6 = st.columns(3)
            col4.metric("Panjang Judul",    f"{len(headline.split())} kata")
            col5.metric("Kata Kapital",
                        sum(1 for w in headline.split() if w.isupper() and len(w) > 1))
            col6.metric("Diawali Angka",
                        "Ya" if re.match(r'^\d+', headline.strip()) else "Tidak")

    st.divider()

    # ── Contoh judul ──────────────────────────────────────────
    with st.expander("💡 Contoh Judul untuk Dicoba"):
        st.markdown("**🔴 Clickbait**")
        for j in [
            "VIRAL!! Ternyata Ini Rahasia Artis Korea Bikin Netizen SYOK!",
            "5 Cara Ampuh Diet dalam Seminggu, Nomor 3 Mengejutkan!",
            "Kamu Tidak Akan Percaya Apa yang Terjadi Selanjutnya...",
        ]:
            st.markdown(f"- {j}")

        st.markdown("**🟢 Bukan Clickbait**")
        for j in [
            "Pemerintah Umumkan Kebijakan Baru Terkait Subsidi BBM",
            "DPR Sahkan RUU Kesehatan dalam Rapat Paripurna",
            "Bank Indonesia Pertahankan Suku Bunga Acuan di Level 6 Persen",
        ]:
            st.markdown(f"- {j}")

    # ── Footer ────────────────────────────────────────────────
    st.divider()
    st.caption(
        "Dibuat untuk keperluan penelitian klasifikasi teks berita Indonesia. "
        "Model LSTM dilatih menggunakan dataset berita dari berbagai portal Indonesia."
    )
