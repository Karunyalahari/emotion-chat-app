# fake_apology_detector.py
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

# -----------------------
# Built-in Demo Dataset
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
    s = re.sub(r'http\S+', '', s)         # remove urls
    s = re.sub(r'@\w+', '', s)            # remove mentions
    s = re.sub(r'[^a-z0-9\s]', ' ', s)    # keep alphanum and spaces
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
y_pred = pipeline.predict(X_test)
print("✅ Training complete")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred, digits=4))

# Save model
joblib.dump(pipeline, "fake_apology_model.joblib")
print("\nModel saved as fake_apology_model.joblib")

# -----------------------
# Interactive Prediction
# -----------------------
def predict_text(text):
    text_clean = clean_text(text)
    pred = pipeline.predict([text_clean])[0]
    proba = pipeline.predict_proba([text_clean])[0][pred]
    label_map = {1: "Sincere", 0: "Fake / Performative"}
    return label_map[pred], proba

while True:
    user_in = input("\nEnter apology text (or 'quit' to exit): ")
    if user_in.lower() == "quit":
        break
    label, prob = predict_text(user_in)
    print(f"Prediction: {label} (Confidence: {prob:.2%})")
