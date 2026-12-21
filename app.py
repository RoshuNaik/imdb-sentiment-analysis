import re
import joblib
import streamlit as st
from bs4 import BeautifulSoup

# Page configuration
st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="centered",
)

@st.cache_resource
def load_artifacts():
    """Load the pre-trained model and TF-IDF vectorizer."""
    model = joblib.load("model.joblib")
    tfidf = joblib.load("tfidf.joblib")
    return model, tfidf

def preprocess_text(review: str) -> str:
    """Apply the exact preprocessing pipeline used during training."""
    review = BeautifulSoup(review, "html.parser").get_text(" ")
    review = review.lower().strip()
    review = re.sub(r"[^a-zA-Z0-9\s]", "", review)
    return review

def predict_sentiment(review: str, model, tfidf):
    """Preprocess, vectorize, and predict sentiment probabilities."""
    cleaned_review = preprocess_text(review)
    review_vector = tfidf.transform([cleaned_review])
    probabilities = model.predict_proba(review_vector)[0]
    neg_prob = float(probabilities[0])
    pos_prob = float(probabilities[1])
    label = "Positive" if pos_prob >= neg_prob else "Negative"
    return label, neg_prob, pos_prob

# UI
st.title("🎬 Movie Review Sentiment Analysis")
st.write("Enter a movie review below to predict whether it is **Positive** or **Negative**.")

try:
    model, tfidf = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Please ensure `model.joblib` and `tfidf.joblib` "
        "are in the same directory as `app.py`."
    )
    st.stop()

review_input = st.text_area(
    "Movie Review",
    placeholder="Type or paste a movie review here...",
    height=150,
)

if st.button("Analyze Sentiment", type="primary"):
    if not review_input.strip():
        st.warning("Please enter a movie review before clicking Analyze.")
    else:
        label, neg_prob, pos_prob = predict_sentiment(review_input, model, tfidf)

        if label == "Positive":
            st.success(f"**Prediction: Positive** ({pos_prob * 100:.2f}% confidence)")
        else:
            st.error(f"**Prediction: Negative** ({neg_prob * 100:.2f}% confidence)")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Positive Probability", f"{pos_prob * 100:.2f}%")
            st.progress(pos_prob)
        with col2:
            st.metric("Negative Probability", f"{neg_prob * 100:.2f}%")
            st.progress(neg_prob)
