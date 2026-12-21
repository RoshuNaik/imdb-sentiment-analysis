
End-to-end NLP project using IMDB reviews. TF-IDF, Logistic Regression and an interactive Gradio application.


# 🎬 IMDb Movie Review Sentiment Analysis

**An interactive Natural Language Processing (NLP) application that classifies movie reviews as Positive or Negative.**

Built with **Python · Streamlit · Scikit-learn · TF-IDF · Logistic Regression**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/ML-Logistic%20Regression-orange)](https://scikit-learn.org/)
[![NLP](https://img.shields.io/badge/ NLP-TF--IDF-success)](https://scikit-learn.org/)

</div>

---

## 🖥️ Application Preview

<p align="center">
  <img src="assets/movie-review-sentiment-analysis.png"
       alt="IMDb Sentiment Analysis Dashboard"
       width="90%">
</p>


## 📌 Project Overview

**IMDb Movie Review Sentiment Analysis** is an end-to-end NLP project that predicts whether a written movie review expresses a positive or negative opinion.

The application accepts a review as text, applies the same text-cleaning process used by the project, converts the text into TF-IDF features, and uses a pre-trained Logistic Regression model to predict the sentiment.

The result is displayed in a simple Streamlit interface with positive and negative probability percentages and a confidence progress bar.

## 🖥️ Application Preview

<p align="center">
  <img src="assets/movie-review-sentiment-analysis.png" alt="Movie Review Sentiment Analysis Streamlit application showing a positive review prediction and confidence scores" width="90%">
</p>

*Example interface output. The percentages shown are for the sample review entered in the screenshot; they are not the model's overall test accuracy.*

## ✨ Key Features

- **Review input:** Enter a movie review directly into the application.
- **Text preprocessing:** Removes HTML content, converts text to lowercase, trims whitespace, and removes unsupported special characters.
- **TF-IDF vectorization:** Converts cleaned text into numerical features.
- **Sentiment prediction:** Uses a pre-trained Logistic Regression classifier.
- **Probability display:** Shows positive and negative prediction probabilities.
- **Interactive interface:** Presents the result through Streamlit metrics and a progress bar.
- **Saved model artifacts:** Loads the trained model and TF-IDF vectorizer from Joblib files.

## ⚙️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Scikit-learn | Machine learning and TF-IDF workflow |
| Logistic Regression | Sentiment classification model |
| TF-IDF | Text feature extraction |
| BeautifulSoup | HTML text cleaning |
| Joblib | Loading saved model artifacts |
| SciPy | Supporting scientific-computing dependency |

## 🔄 How It Works

1. **Input:** The user enters a movie review.
2. **Preprocessing:** HTML tags are removed, text is converted to lowercase, and unwanted characters are cleaned.
3. **Vectorization:** The saved TF-IDF vectorizer transforms the cleaned review into numerical features.
4. **Prediction:** The Logistic Regression model predicts the sentiment.
5. **Probabilities:** The application obtains positive and negative class probabilities.
6. **Output:** The predicted sentiment and probability percentages are displayed in the Streamlit interface.

## 🗂️ Project Structure

```text
imdb-sentiment-analysis/
│
├── app.py
├── model.joblib
├── tfidf.joblib
├── requirements.txt
├── README.md
│
└── assets/
    └── movie-review-sentiment-analysis.png
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/RoshuNaik/imdb-sentiment-analysis.git
cd imdb-sentiment-analysis
```

### 2. Create and activate a virtual environment (recommended)

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Check the model files

Make sure these two files are in the project root, alongside `app.py`:

- `model.joblib`
- `tfidf.joblib`

### 5. Start the application

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser to use the application.

## 🧪 Example

**Sample review**

```text
The movie was excellent. The story was engaging and the performances were impressive.
```

Enter the text in the application and select **Analyze Sentiment**. The app displays the predicted review sentiment and the model's positive and negative probabilities.

*Predictions depend on the review text and the trained model. A probability score is not the same as overall model accuracy.*

## 📦 Model Artifacts

| File | Description |
|---|---|
| `model.joblib` | Saved Logistic Regression model |
| `tfidf.joblib` | Saved TF-IDF vectorizer |

Both artifacts are loaded by `app.py` when the application starts. The vectorizer used during inference must be the one compatible with the trained model.

## 🎯 Project Objective

The objective is to demonstrate a practical NLP workflow—from text preprocessing and feature extraction to machine learning inference—through an easy-to-use web application.

## 🔮 Possible Future Enhancements

- Add model evaluation metrics such as accuracy, precision, recall, and F1-score.
- Add a confusion matrix and classification report.
- Support batch prediction for multiple reviews.
- Improve the interface with review history and visual summaries.
- Deploy the application so it can be accessed online.

## 👤 Author

**Roshan Jadhav**

- GitHub: [@RoshuNaik](https://github.com/RoshuNaik)
- Project Repository: [IMDb Sentiment Analysis](https://github.com/RoshuNaik/imdb-sentiment-analysis)

---

<div align="center">

**If you find this project useful, consider giving the repository a ⭐**

*Built as a practical machine learning and NLP project.*

</div>
