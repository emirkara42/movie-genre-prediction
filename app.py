import streamlit as st
import joblib
import re
import nltk
import json
import os
from nltk.corpus import stopwords

# --- 1. Sayfa Ayarları ---
st.set_page_config(
    page_title="AI Film Türü Tahmini",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. Önbellekleme ve Model Yükleme ---
@st.cache_resource
def load_resources():
    try:
        nltk.download('stopwords', quiet=True)
        stop_words = set(stopwords.words('english'))

        vec = joblib.load("encodings/tfidf_vectorizer.pkl")
        binarizer = joblib.load("encodings/label_binarizer.pkl")

        m_logreg = joblib.load("models/model_logreg.pkl")
        m_nb = joblib.load("models/model_nb.pkl")
        m_svm = joblib.load("models/model_linear_svm.pkl")
        
        # k-NN Model Kontrolü
        m_knn = None
        if os.path.exists("models/model_knn.pkl"):
            m_knn = joblib.load("models/model_knn.pkl")

        # YENİ: Başarı Puanlarını (Metrics) Yükle
        metrics = {}
        if os.path.exists("models/model_metrics.json"):
            with open("models/model_metrics.json", "r") as f:
                metrics = json.load(f)

        return vec, binarizer, m_logreg, m_nb, m_svm, m_knn, metrics, stop_words
    except Exception as e:
        st.error(f"HATA: Kaynaklar yüklenirken sorun oluştu. Detay: {e}")
        return None, None, None, None, None, None, None, None

# Kaynakları yükle
tfidf_vectorizer, mlb, model_logreg, model_nb, model_svm, model_knn, model_metrics, stop_words = load_resources()

# Modelleri sözlüğe al
models = {
    "Logistic Regression": model_logreg,  # İsimler main.ipynb'deki kayıtla aynı olmalı
    "Naive Bayes": model_nb,
    "Linear SVM": model_svm
}

if model_knn:
    models["k-NN (k=5)"] = model_knn # İsim main.ipynb'deki kayıtla aynı olmalı (örn: k-NN (k=5))


# --- 3. Yardımcı Fonksiyonlar ---
def preprocess_text(text: str) -> str:
    if not text: return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)


# --- 4. Arayüz Tasarımı ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2809/2809590.png", width=100)
    st.title("Proje Hakkında")
    st.info("Bu proje, makine öğrenmesi modellerini kullanarak film senaryolarını sınıflandırır.")
    st.write("---")
    
    # Sidebar'da Genel Model Başarılarını Gösterelim
    if model_metrics:
        st.subheader("🏆 Model Başarıları (F1 Score)")
        for m_name, scores in model_metrics.items():
            st.caption(f"**{m_name}:** {scores.get('f1_micro', '-')}")

st.title("🎬 Sinematik Zeka: Film Türü Tahmini")
st.markdown("Film senaryosunu girin, modeller türünü tahmin etsin.")
st.divider()

if 'user_input' not in st.session_state:
    st.session_state['user_input'] = ""

col_btn1, col_btn2, col_btn3 = st.columns(3)
if col_btn1.button("Örnek 1: Uzaylı İstilası 👽"):
    st.session_state['user_input'] = "A secret agent travels to space to save the world from an alien invasion using advanced weapons."
if col_btn2.button("Örnek 2: Romantik Dram 💖"):
    st.session_state['user_input'] = "A young woman falls in love with a pianist in a rainy city, but their families oppose it."
if col_btn3.button("Örnek 3: Korku Evi 👻"):
    st.session_state['user_input'] = "Teenagers find a haunted house in a dark forest with ghosts and blood everywhere."

user_plot = st.text_area("Senaryo Özeti (İngilizce):", value=st.session_state['user_input'], height=150)
predict_btn = st.button("🚀 Analiz Et", type="primary", use_container_width=True)

# --- 5. Tahmin ve Sonuç ---
if predict_btn and user_plot.strip():
    with st.spinner('Modeller çalışıyor...'):
        clean_text = preprocess_text(user_plot)
        X_input = tfidf_vectorizer.transform([clean_text])

        st.divider()
        st.subheader("📊 Tahminler")

        cols = st.columns(len(models))

        for (model_name, model), col in zip(models.items(), cols):
            with col:
                # Tahmin
                y_pred_bin = model.predict(X_input)
                predicted_labels = mlb.inverse_transform(y_pred_bin)[0]
                
                # Modelin Puanını Al (JSON'dan)
                # Not: JSON'daki isimle buradaki 'model_name' eşleşmeli.
                # Eşleşmezse varsayılan değer döner.
                score_info = model_metrics.get(model_name, {})
                f1_score = score_info.get("f1_micro", "N/A")

                # Kart Görünümü
                with st.container(border=True):
                    # Başlık ve Skor Yan Yana
                    st.markdown(f"### {model_name}")
                    st.caption(f"⭐ **F1 Başarısı:** {f1_score}")
                    st.divider()

                    if len(predicted_labels) == 0:
                        st.warning("Tür bulunamadı.")
                    else:
                        for label in predicted_labels:
                            if "SVM" in model_name:
                                st.success(f"✅ {label}")
                            elif "k-NN" in model_name:
                                st.error(f"📍 {label}")
                            else:
                                st.info(f"🔹 {label}")

elif predict_btn:
    st.warning("Lütfen metin girin.")