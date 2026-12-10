import streamlit as st
import joblib
from pathlib import Path
import pandas as pd


st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)

# Load trained models
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_models():
    tfidf = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")
    model = joblib.load(BASE_DIR / "fake_news_model.pkl")
    return tfidf, model

tfidf, model = load_models()

# Application heading
st.title("📰 Fake News Detection System")
st.subheader("AI-powered News Classification")

st.write(
    "Enter a news article below to analyse it "
    "using our trained machine learning model."
)

st.divider()

# Initialize prediction history
if "history" not in st.session_state:
    st.session_state.history = []
# News input
st.subheader("📝 Enter News Article")

def reset_article():
    st.session_state.news_input = ""

news = st.text_area(
    "Paste your news article:",
    placeholder="Enter your news article here...",
    key="news_input"
)

if st.button("🔍 ANALYSE NEWS", use_container_width=True):

    if len(news.strip()) < 20:
        st.warning("Please enter a longer news article.")

    else:
        prediction = model.predict([news])[0]
        st.divider()
        st.subheader("📊 Prediction Result")

        if prediction == 1:
            st.error("🚨 FAKE NEWS PREDICTED")

        elif prediction == 0:
            st.success("✅ REAL NEWS PREDICTED")

        else:
            st.warning(f"Predicted class: {prediction}")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([news])[0]
            # Save prediction in history
            result = "FAKE" if prediction == 1 else "REAL"

            st.session_state.history.append({
            "News": news[:100],
            "Prediction": result
            })
            st.subheader("Model Prediction Scores")

            for label, probability in zip(
                model.classes_, probabilities
            ):
                name = "FAKE" if label == 1 else "REAL" if label == 0 else str(label)

                st.write(f"{name}: {probability:.2%}")
                st.progress(float(probability))

st.divider()

st.caption(
    "Predictions are based on learned dataset patterns "
    "and are not independent fact-checks."
)
# Prediction Dashboard

st.divider()

st.header("📊 Prediction Dashboard")

if "history" not in st.session_state:
    st.session_state.history = []

total = len(st.session_state.history)

real_count = sum(
    1 for item in st.session_state.history
    if item["Prediction"] == "REAL"
)

fake_count = sum(
    1 for item in st.session_state.history
    if item["Prediction"] == "FAKE"
)

col1, col2 = st.columns(2)

with col1:
    st.metric("Real News", real_count)

with col2:
    st.button(
        "🔄 RESET ARTICLE",
        on_click=reset_article
    )

# Prediction History
st.divider()

st.header("📜 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True
    )

    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No predictions available yet.")
    
    # Download Prediction History

import pandas as pd

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction History",
        data=csv,
        file_name="Fake_News_Prediction_History.csv",
        mime="text/csv"
    )