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

# ==============================
# PROFESSIONAL APP STYLING
# ==============================

st.markdown("""
<style>

/* Main heading */
h1 {
    font-weight: 800;
    letter-spacing: -1px;
}

/* Subheadings */
h2, h3 {
    font-weight: 700;
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    font-weight: 700;
    border: none;
    transition: 0.3s;
}

.stButton > button:hover {
    transform: scale(1.02);
}

/* Text area */
.stTextArea textarea {
    border-radius: 12px;
    border: 1px solid #64748b;
}

/* Metric styling */
[data-testid="stMetric"] {
    background-color: rgba(100, 116, 139, 0.10);
    padding: 15px;
    border-radius: 12px;
}

/* Divider */
hr {
    margin-top: 25px;
    margin-bottom: 25px;
}

</style>
""", unsafe_allow_html=True)


# ==============================
# SIDEBAR
# ==============================

with st.sidebar:

    st.title("📰 News Detector")

    st.caption("AI-Powered Classification System")

    st.divider()

    st.subheader("🎯 Classification Rules")

    st.success("REAL: Confidence ≥ 75%")

    st.error("FAKE: Confidence ≥ 75%")

    st.warning("UNCERTAIN: Neither reaches 75%")

    st.divider()

    st.subheader("⚙️ Project Information")

    st.write("**Technology:** Machine Learning")

    st.write("**NLP Technique:** TF-IDF")

    st.write("**Models:** Logistic Regression / Naive Bayes")

    st.write("**Interface:** Streamlit")

    st.divider()

    st.caption("Developed as a BCA AIML project.")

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
        probabilities = model.predict_proba([news])[0]

        # Get REAL and FAKE confidence scores
        real_score = 0.0
        fake_score = 0.0

        for label, probability in zip(model.classes_, probabilities):

            if label == 0:
                real_score = float(probability)

            elif label == 1:
                fake_score = float(probability)

        # Set confidence threshold
        THRESHOLD = 0.75
        st.info(
        "🎯 Classification Threshold: 75% | "
        "Predictions below this confidence level are marked UNCERTAIN."
        )  
        st.divider()
        st.subheader("📊 Prediction Result")

        # Decide the final result
        if real_score >= THRESHOLD:
            result = "REAL"
            st.success("✅ REAL NEWS — High Confidence")

        elif fake_score >= THRESHOLD:
            result = "FAKE"
            st.error("🚨 FAKE NEWS — High Confidence")

        else:
            result = "UNCERTAIN"
            st.warning("⚠️ UNCERTAIN — Needs Further Verification")

        # Display confidence scores
        st.subheader("🎯 Model Confidence Scores")

        col1, col2 = st.columns(2)

        with col1:
            st.write("🟢 REAL NEWS")
            st.progress(real_score)
            st.metric("Real Confidence", f"{real_score:.2%}")

        with col2:
            st.write("🔴 FAKE NEWS")
            st.progress(fake_score)
            st.metric("Fake Confidence", f"{fake_score:.2%}")

        # Save prediction in history
        st.session_state.history.append({
            "News": news[:100],
            "Prediction": result,
            "Real Confidence": f"{real_score:.2%}",
            "Fake Confidence": f"{fake_score:.2%}"
        })

st.divider()

st.caption(
    "Predictions are based on learned dataset patterns "
    "and are not independent fact-checks."
)
# Prediction Dashboard

# ==============================
# PROFESSIONAL PREDICTION DASHBOARD
# ==============================

st.divider()

# Custom CSS Styling
st.markdown("""
<style>

.metric-card {
    background: linear-gradient(135deg, #172554, #1e3a8a);
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #334155;
    margin-bottom: 10px;
}

.metric-title {
    color: #cbd5e1;
    font-size: 16px;
    font-weight: 600;
}

.metric-value {
    color: white;
    font-size: 32px;
    font-weight: bold;
}

.dashboard-heading {
    font-size: 28px;
    font-weight: bold;
    margin-bottom: 5px;
}

.dashboard-subtitle {
    color: #94a3b8;
    font-size: 14px;
    margin-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)


st.markdown(
    '<div class="dashboard-heading">📊 Prediction Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'Monitor and analyse your news classification activity'
    '</div>',
    unsafe_allow_html=True
)


# Calculate statistics
total = len(st.session_state.history)

real_count = sum(
    1 for item in st.session_state.history
    if item["Prediction"] == "REAL"
)

fake_count = sum(
    1 for item in st.session_state.history
    if item["Prediction"] == "FAKE"
)

uncertain_count = sum(
    1 for item in st.session_state.history
    if item["Prediction"] == "UNCERTAIN"
)


# Four Dashboard Cards
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">📰 Total Analysed</div>
        <div class="metric-value">{total}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">🟢 Real News</div>
        <div class="metric-value">{real_count}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">🔴 Fake News</div>
        <div class="metric-value">{fake_count}</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">🟡 Uncertain</div>
        <div class="metric-value">{uncertain_count}</div>
    </div>
    """, unsafe_allow_html=True)


# Reset Article Button
st.write("")

col1, col2 = st.columns([3, 1])

with col2:
    st.button(
        "🔄 RESET ARTICLE",
        on_click=reset_article,
        use_container_width=True
    )


# Prediction Distribution
st.divider()

st.subheader("📈 Prediction Distribution")

if total > 0:

    distribution_df = pd.DataFrame({
        "Category": ["REAL", "FAKE", "UNCERTAIN"],
        "Count": [real_count, fake_count, uncertain_count]
    })

    st.bar_chart(
        distribution_df.set_index("Category"),
        use_container_width=True
    )

else:
    st.info("Analyse some news articles to view prediction statistics.")


# Prediction History
st.divider()

st.subheader("📜 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    with col1:
        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download History as CSV",
            data=csv,
            file_name="Fake_News_Prediction_History.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:
        if st.button(
            "🗑️ Clear History",
            use_container_width=True
        ):
            st.session_state.history = []
            st.rerun()

else:
    st.info("No predictions available yet. Start analysing news articles!")