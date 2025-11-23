import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords

# --- 1. Sayfa Ayarları (En başa yazılmalı) ---
st.set_page_config(
    page_title="AI Film Türü Tahmini",
    page_icon="🎬",
    layout="wide",  # Yan yana kolonlar için geniş görünüm
    initial_sidebar_state="expanded"
)


# --- 2. Önbellekleme ve Model Yükleme ---
# Modelleri her seferinde tekrar yüklememek için cache kullanıyoruz
@st.cache_resource
def load_resources():
    try:
        # Stopwords kontrolü
        nltk.download('stopwords', quiet=True)
        stop_words = set(stopwords.words('english'))

        # Dosyaları yükle
        vec = joblib.load("encodings/tfidf_vectorizer.pkl")
        binarizer = joblib.load("encodings/label_binarizer.pkl")

        m_logreg = joblib.load("models/model_logreg.pkl")
        m_nb = joblib.load("models/model_nb.pkl")
        m_svm = joblib.load("models/model_linear_svm.pkl")

        return vec, binarizer, m_logreg, m_nb, m_svm, stop_words
    except FileNotFoundError:
        st.error(
            "HATA: Model dosyaları bulunamadı. Lütfen 'models' ve 'encodings' klasörlerinin doğru yerde olduğundan emin olun.")
        return None, None, None, None, None, None


# Kaynakları yükle
tfidf_vectorizer, mlb, model_logreg, model_nb, model_svm, stop_words = load_resources()

# Modelleri sözlüğe al
models = {
    "Lojistik Regresyon": model_logreg,
    "Naive Bayes": model_nb,
    "Linear SVM (Şampiyon)": model_svm
}


# --- 3. Yardımcı Fonksiyonlar ---
def preprocess_text(text: str) -> str:
    if not text: return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)


# --- 4. Arayüz Tasarımı ---

# Yan Panel (Sidebar) - Proje Bilgisi
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2809/2809590.png", width=100)
    st.title("Proje Hakkında")
    st.info(
        """
        Bu proje, **CMU Movie Summary Corpus** veri seti kullanılarak geliştirilmiştir.

        **Kullanılan Teknolojiler:**
        * NLP (TF-IDF)
        * Machine Learning (OneVsRest)
        * Python & Streamlit
        """
    )
    st.write("---")
    st.caption("Geliştirici: Muammer Emir Kara")

# Ana Başlık
st.title("🎬 Sinematik Zeka: Film Türü Tahmini")
st.markdown("Film senaryosunu girin, yapay zeka modelleri hangi türe ait olduğunu tahmin etsin.")

st.divider()

# Input Alanı Yönetimi (Session State ile)
if 'user_input' not in st.session_state:
    st.session_state['user_input'] = ""

# Hızlı Örnek Butonları
st.markdown("##### 🎲 Hızlıca Denemek İçin Seçin:")
col_btn1, col_btn2, col_btn3 = st.columns(3)

if col_btn1.button("Örnek 1: Uzaylı İstilası 👽"):
    st.session_state[
        'user_input'] = "A secret agent travels to space to save the world from an alien invasion using advanced weapons."
if col_btn2.button("Örnek 2: Romantik Dram 💖"):
    st.session_state[
        'user_input'] = "A young woman falls in love with a pianist in a rainy city, but their families oppose it."
if col_btn3.button("Örnek 3: Korku Evi 👻"):
    st.session_state['user_input'] = "Teenagers find a haunted house in a dark forest with ghosts and blood everywhere."

# Metin Giriş Kutusu
user_plot = st.text_area(
    "Senaryo Özeti (İngilizce):",
    value=st.session_state['user_input'],
    height=150,
    placeholder="Filmin konusunu buraya yazın veya yukarıdaki örneklerden birini seçin..."
)

# Tahmin Butonu
predict_btn = st.button("🚀 Analiz Et ve Tahminle", type="primary", use_container_width=True)

# --- 5. Tahmin ve Sonuç Gösterimi ---
if predict_btn and user_plot.strip():

    with st.spinner('Yapay zeka senaryoyu okuyor...'):
        # Ön işleme ve Vektörleştirme
        clean_text = preprocess_text(user_plot)
        X_input = tfidf_vectorizer.transform([clean_text])

        st.divider()
        st.subheader("📊 Tahmin Sonuçları")

        # Sonuçları 3 kolona böl
        col1, col2, col3 = st.columns(3)
        cols = [col1, col2, col3]

        # Her modeli bir kolona yerleştir
        for (model_name, model), col in zip(models.items(), cols):
            with col:
                # Tahmin yap
                y_pred_bin = model.predict(X_input)
                predicted_labels = mlb.inverse_transform(y_pred_bin)[0]

                # Kart Görünümü (Container ile)
                with st.container(border=True):
                    st.markdown(f"### {model_name}")

                    if len(predicted_labels) == 0:
                        st.warning("⚠️ Tür tespit edilemedi.")
                    else:
                        # Etiketleri tek tek bas
                        for label in predicted_labels:
                            if model_name.startswith("Linear SVM"):
                                st.success(f"✅ {label}")  # Kazanan model yeşil
                            else:
                                st.info(f"🔹 {label}")  # Diğerleri mavi

elif predict_btn and not user_plot.strip():
    st.warning("Lütfen analiz için bir metin girin.")