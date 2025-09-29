import streamlit as st
from transformers import pipeline
from deep_translator import GoogleTranslator
from langdetect import detect
import json
import os
from datetime import datetime

# ===== File to store all sessions =====
SESSIONS_FILE = "chat_sessions.json"

# ===== Load pre-trained emotion classifier =====
classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=True
)

# ===== Emojis for emotions =====
emotion_icons = {
    "joy": "😃",
    "anger": "😡",
    "sadness": "😢",
    "fear": "😨",
    "love": "😍",
    "surprise": "😲",
    "disgust": "🤢",
    "neutral": "😐"
}

# ===== Helper Functions =====
def load_sessions():
    """Load all saved chat sessions."""
    if os.path.exists(SESSIONS_FILE):
        with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_sessions(sessions):
    """Save all chat sessions."""
    with open(SESSIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(sessions, f, ensure_ascii=False, indent=2)

def new_session_name():
    """Generate a unique session name based on time."""
    return datetime.now().strftime("Session_%Y%m%d_%H%M%S")

# ===== Streamlit App Config =====
st.set_page_config(page_title="💬 Emotion Chat App", layout="centered")

st.markdown("<h1 style='text-align: center;'>💬 Multi-Language Emotion Chat</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Chat in any language and see AI detect emotions like WhatsApp!</p>", unsafe_allow_html=True)

# ===== Load sessions =====
if "sessions" not in st.session_state:
    st.session_state.sessions = load_sessions()

# ===== Select or Create Session =====
session_names = list(st.session_state.sessions.keys())
if not session_names:
    st.session_state.current_session = new_session_name()
    st.session_state.sessions[st.session_state.current_session] = []
else:
    st.session_state.current_session = st.sidebar.selectbox(
        "📂 Select a Chat Session",
        session_names,
        index=len(session_names) - 1
    )

if st.sidebar.button("➕ New Chat Session"):
    new_name = new_session_name()
    st.session_state.sessions[new_name] = []
    st.session_state.current_session = new_name
    save_sessions(st.session_state.sessions)
    st.experimental_rerun()

if st.sidebar.button("🗑️ Delete Current Session"):
    del st.session_state.sessions[st.session_state.current_session]
    save_sessions(st.session_state.sessions)
    st.experimental_rerun()

# ===== Input Form =====
with st.form("chat_input", clear_on_submit=True):
    user_input = st.text_input("Type a message:")
    submitted = st.form_submit_button("Send")

if submitted and user_input:
    try:
        # Detect language
        detected_lang = detect(user_input)

        # Translate if needed
        if detected_lang != "en":
            translated_text = GoogleTranslator(source="auto", target="en").translate(user_input)
        else:
            translated_text = user_input

        # Emotion classification
        results = classifier(translated_text)[0]
        sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)
        top_emotion = sorted_results[0]['label']
        emoji = emotion_icons.get(top_emotion.lower(), "🤔")
        confidence = sorted_results[0]['score']

        # Save message to current session
        new_message = {
            "text": user_input,
            "lang": detected_lang,
            "translation": translated_text,
            "emotion": top_emotion,
            "emoji": emoji,
            "confidence": confidence
        }
        st.session_state.sessions[st.session_state.current_session].append(new_message)

        # Save sessions to file
        save_sessions(st.session_state.sessions)

    except Exception as e:
        st.error(f"⚠️ Error: {e}")

# ===== Display Chat History =====
chat_history = st.session_state.sessions[st.session_state.current_session]

for msg in chat_history:
    st.markdown(
        f"""
        <div style="margin:10px; padding:15px; border-radius:15px; background-color:#e6f0ff;">
            <p style="font-size:16px;"><b>You:</b> {msg['text']}</p>
            {"<p><i>Translated:</i> " + msg['translation'] + "</p>" if msg['lang'] != "en" else ""}
            <p style="font-size:18px;">{msg['emoji']} <b>{msg['emotion']}</b> (confidence: {msg['confidence']:.2f})</p>
        </div>
        """,
        unsafe_allow_html=True
    )
