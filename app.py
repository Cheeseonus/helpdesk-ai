from pathlib import Path
from io import StringIO

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# -----------------------------
# Page setup and visual styling
# -----------------------------
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧",
    layout="centered"
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #f4f7fb 0%, #ffffff 55%);
    }
    .main .block-container {
        max-width: 900px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    .hero {
        padding: 1.6rem 1.8rem;
        border-radius: 18px;
        background: linear-gradient(115deg, #14213d, #245b91);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {
        color: white;
        margin-bottom: .25rem;
    }
    .hero p {
        color: #e7eef8;
        margin-bottom: 0;
        font-size: 1.02rem;
    }
    .notice {
        padding: .9rem 1rem;
        border-radius: 10px;
        background: #fff7e6;
        border: 1px solid #f0d99c;
        color: #684d12;
        font-size: .92rem;
    }
    .result {
        padding: 1.1rem 1.2rem;
        border-radius: 12px;
        background: #eaf3ff;
        border: 1px solid #bfd8f5;
        color: #163c67;
        margin-top: .8rem;
    }
    div.stButton > button {
        width: 100%;
        border-radius: 10px;
        min-height: 3rem;
        font-weight: 650;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🎧 HelpDesk AI</h1>
    <p>Sort support requests into the right department with a machine-learning text classifier.</p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Enter a support request below. The model analyzes the wording and predicts "
    "whether the request belongs to Technology, Billing, or Account Access."
)

# -----------------------------
# Load and validate the practice data
# -----------------------------
DATA_PATH = Path(__file__).resolve().parent / "tickets.csv"
EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30,
}

@st.cache_data
def load_csv(csv_contents):
    return pd.read_csv(StringIO(csv_contents))

@st.cache_resource
def train_and_evaluate(csv_contents):
    data = load_csv(csv_contents)

    required_columns = {"request", "category"}
    if not required_columns.issubset(data.columns):
        raise ValueError("The CSV must contain columns named request and category.")

    data = data[["request", "category"]].copy()

    if data.isna().any().any():
        raise ValueError("The CSV contains missing values. Every request needs a category.")

    data["request"] = data["request"].astype(str).str.strip()
    data["category"] = data["category"].astype(str).str.strip()

    if (data["request"] == "").any() or (data["category"] == "").any():
        raise ValueError("The CSV contains blank requests or categories.")

    if len(data) != 90:
        raise ValueError(f"The CSV must contain exactly 90 requests. It currently contains {len(data)}.")

    actual_counts = data["category"].value_counts().to_dict()
    if actual_counts != EXPECTED_COUNTS:
        raise ValueError(
            "The category counts must be exactly 30 Technology, 30 Billing, "
            "and 30 Account Access."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        data["request"],
        data["category"],
        test_size=0.20,
        random_state=42,
        stratify=data["category"],
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    # Fit only on the training portion.
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, actual_counts, accuracy, len(X_test)

try:
    if not DATA_PATH.exists():
        st.error(
            "I could not find tickets.csv. Put tickets.csv in the same folder as app.py, "
            "then restart the app."
        )
        st.stop()

    csv_contents = DATA_PATH.read_text(encoding="utf-8")
    model, counts, test_accuracy, test_size = train_and_evaluate(csv_contents)

except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Your practice data could not be used: {error}")
    st.info("Check that tickets.csv has the required columns and exactly 90 valid rows.")
    st.stop()

# -----------------------------
# Dataset and model information
# -----------------------------
st.subheader("Practice dataset")
metric1, metric2, metric3 = st.columns(3)
metric1.metric("Total requests", "90")
metric2.metric("Test examples", str(test_size))
metric3.metric("Test accuracy", f"{test_accuracy:.1%}")

counts_frame = pd.DataFrame({
    "Category": list(EXPECTED_COUNTS.keys()),
    "Requests": [counts[name] for name in EXPECTED_COUNTS],
})
st.dataframe(counts_frame, hide_index=True, use_container_width=True)

st.caption(
    "Accuracy measures performance on the 18 fictional test examples. "
    "It does not measure confidence in any individual prediction."
)

st.divider()

# -----------------------------
# Request classification
# -----------------------------
st.subheader("Classify a support request")
request_text = st.text_area(
    "Describe the problem:",
    height=150,
    placeholder="Example: My computer keeps freezing when I open programs..."
)

if st.button("Classify Request", type="primary"):
    if not request_text.strip():
        st.warning("Please enter a support request before clicking Classify Request.")
    else:
        prediction = model.predict([request_text.strip()])[0]
        st.markdown(
            f'<div class="result"><strong>Predicted category</strong><br>'
            f'<span style="font-size:1.45rem;">{prediction}</span></div>',
            unsafe_allow_html=True,
        )

st.divider()

# -----------------------------
# Examples and explanation
# -----------------------------
st.subheader("Try these example requests")
st.markdown("""
- **Technology:** My computer keeps freezing.
- **Billing:** I was charged twice this month.
- **Account Access:** I forgot my password.
""")

with st.expander("How It Works"):
    st.write(
        "1. The app loads 90 fictional support requests from tickets.csv. "
        "2. It separates the examples into training data (80%) and test data (20%). "
        "3. TF-IDF converts request text into numerical features. "
        "4. Logistic Regression learns patterns connecting words to categories. "
        "5. The model predicts a category for the request you enter."
    )
    st.write(
        "The model is trained on the training examples only. The separate test examples "
        "are used to estimate how well it classifies unseen requests from this fictional dataset."
    )

st.markdown("""
<div class="notice">
Classroom prototype trained on fictional examples. Predictions may be incorrect.
Unrelated requests may still receive a category.
</div>
""", unsafe_allow_html=True)
