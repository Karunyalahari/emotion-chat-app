# app.py
import re
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import streamlit as st

# -----------------------
# Demo Dataset
# -----------------------
data = {
    "text": [
        # Sincere (1)
        "We sincerely apologize for our mistake and will make it right.",
        "We are deeply sorry for the harm caused and will take steps to fix this.",
        "Our team apologizes for the oversight and accepts responsibility.",
        "We apologize and are committed to preventing this in the future.",
        "Please accept our sincere apology; we understand this was wrong.",
        "We regret this incident and will learn from it.",
        "On behalf of the company, I offer a heartfelt apology.",
        "We apologize unreservedly and will cooperate with investigations.",
        "Apologies to those affected; we will implement corrective measures.",
        "We take full responsibility and are sorry for the pain caused.",
        "We're sorry and are taking immediate action to correct it.",
        "Words cannot express how sorry we are; we will do better.",

        # Fake (0)
        "We're sorry if anyone was offended.",
        "We regret any inconvenience caused.",
        "Apologies for any misunderstanding.",
        "Mistakes were made.",
        "We're sorry for the confusion.",
        "We apologize for the inconvenience caused to some people.",
        "We're sorry — won't happen again (we hope).",
        "We apologize and are looking into it.",
        "If you were offended, we apologize.",
        "We're sorry but we're moving forward.",
        "We apologize for any offense taken.",
        "Sorry about that; our bad."
    ],
    "label": [1]*12 + [0]*12
}
df = pd.DataFrame(data)

# -----------------------
# Text Cleaning
# -----------------------
def clean_text(s):
    s = str(s).lower()
    s = re.sub(r'http\S+', '', s)
    s = re.sub(r'@\w+', '', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

df['text'] = df['text'].map(clean_text)

# -----------------------
# Train Model
# -----------------------
X = df['text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=5000)),
    ('clf', LogisticRegression(max_iter=1000))
])

pipeline.fit(X_train, y_train)
joblib.dump(pipeline, "fake_apology_model.joblib")

# -----------------------
# Streamlit App
# -----------------------
st.set_page_config(page_title="Fake Apology Detector", page_icon="🛑", layout="centered")

st.markdown(
    """
    <style>
    .result-card {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 20px;
        font-weight: bold;
        margin-top: 20px;
    }
    .sincere {
        background-color: #d1f7c4;
        color: #2d572c;
    }
    .fake {
        background-color: #f7c4c4;
        color: #7a1f1f;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🛑 Fake Apology Detector")
st.write("Check if an apology is **Sincere** or **Fake / Performative** using NLP.")

user_input = st.text_area("✍️ Paste apology text here:", "")

if st.button("🔍 Check Authenticity"):
    if user_input.strip():
        text_clean = clean_text(user_input)
        pred = pipeline.predict([text_clean])[0]
        prob = pipeline.predict_proba([text_clean])[0][pred]

        if pred == 1:
            st.markdown(f"<div class='result-card sincere'>✅ Sincere Apology</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='result-card fake'>❌ Fake / Performative Apology</div>", unsafe_allow_html=True)

        st.progress(int(prob*100))
        st.write(f"**Confidence:** {prob:.2%}")
    else:
        st.warning("⚠️ Please enter some text first.")
