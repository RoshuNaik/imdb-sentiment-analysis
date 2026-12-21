import re
from pathlib import Path

import joblib
import streamlit as st
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
VECTORIZER_PATH = BASE_DIR / "tfidf.joblib"

st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="centered",
)


def preprocess_review(text: str) -> str:
    """Matches the notebook's BeautifulSoup + lower + strip + regex cleaning."""
    cleaned = BeautifulSoup(text, "html.parser").get_text(" ")
    cleaned = cleaned.lower().strip()
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", "", cleaned)
    return cleaned


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            "Missing model.joblib or tfidf.joblib in the app directory. "
            "Download both files from Colab's Files panel first."
        )
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


st.title("Movie Review Sentiment Analysis")
st.caption("Powered by the pre-trained IMDb TF-IDF + Logistic Regression artifacts")

try:
    model, vectorizer = load_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

review = st.text_area(
    "Enter your movie review",
    placeholder="e.g., Great pacing and strong performances, though the third act dragged.",
    height=160,
)

if st.button("Analyze Sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a movie review before analyzing.")
    else:
        cleaned_review = preprocess_review(review)
        features = vectorizer.transform([cleaned_review])
        probabilities = model.predict_proba(features)[0]
        pred_label = int(model.predict(features)[0])

        neg_prob = float(probabilities[0])
        pos_prob = float(probabilities[1])

        sentiment = "Positive Review" if pred_label == 1 else "Negative Review"
        st.subheader(sentiment)

        col1, col2 = st.columns(2)
        col1.metric("Positive", f"{pos_prob * 100:.1f}%")
        col2.metric("Negative", f"{neg_prob * 100:.1f}%")

        st.progress(pos_prob, text=f"Positive confidence: {pos_prob:.4f}")