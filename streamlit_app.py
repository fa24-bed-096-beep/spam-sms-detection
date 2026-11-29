import re
import joblib
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="SMS Spam Detection", page_icon="📩")

# Load the saved TF-IDF vectorizer and the best model (saved by the notebook)
@st.cache_resource
def load_files():
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    model = joblib.load("best_model.pkl")
    return vectorizer, model

vectorizer, model = load_files()
stop_words = set(ENGLISH_STOP_WORDS)

# Same cleaning as Step 3 of the notebook (must be identical to training)
def clean_text(text):
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower()
    return " ".join(w for w in text.split() if w not in stop_words)

st.title("📩 SMS Spam Detection System")
st.write("TF-IDF + Machine Learning (best model: Linear SVM). "
         "Paste an SMS and check whether it is **Spam** or **Ham**.")

message = st.text_area("Enter SMS message", height=140,
                       placeholder="e.g. WINNER!! You have won a free prize. Call now to claim")

if st.button("Check Message"):
    if not message.strip():
        st.warning("Please enter an SMS message.")
    else:
        cleaned = clean_text(message)
        if cleaned.strip() == "":
            st.warning("Message has no usable words after cleaning. Please enter a longer message.")
        else:
            label = model.predict(vectorizer.transform([cleaned]))[0]
            if label == "Spam":
                st.error("🚨 SPAM")
            else:
                st.success("✅ HAM (Not Spam)")
