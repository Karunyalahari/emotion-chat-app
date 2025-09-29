import streamlit as st
from transformers import pipeline
from googletrans import Translator
import json
import os
from datetime import datetime

# Load emotion model
emotion_analyzer = pipeline("sentiment-analysis", model="j-hartmann/emotion-english-distilroberta-base")
translator = Translator()

# File for saving chat sessions
SESSION_FILE = "chat_sessions.json"

# Load saved sessions
def load_sessions():
    if os.path.exists(SESSION_FILE):
        with open(SESSION_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

# Save all sessions
def save_sessions(sessions):
    with open(SESSION_FILE, "w", encoding="utf-8") as f:
        json.dump(sessions, f, ensure_ascii=False, indent=4)

# Initialize session state
if "sessions" not in st.session_state:
    st.session_state.sessions = load_sessions()
if "current_session" not in st.session_state:
    st.session_state.current_session = None

# Sidebar controls
st.sidebar.title("📂 Chat Sessions")

session_list = list(st.session_state.sessions.keys())
selected = st.sidebar.selectbox("Select session", options=[""] + session_list)

if selected:
    st.session_state.current_session = selected

if st.sidebar.button("➕ New Chat Session"):
    new_session = f"Session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    st.session_state.sessions[new_session] = []
    st.session_state.current_session = new_session
    save_sessions(st.session_state.sessions)

if st.sidebar.button("🗑️ Delete Current Session"):
    if st.session_state.current_session:
        del st.session_state.sessions[st.session_state.current_session]
        st.session_state.current_session = None
        save_sessions(st.session_state.sessions)

# Emoji mapping
emoji_map = {
    "joy": "😃", "sadness": "😢", "anger": "😡",
    "fear": "😨", "disgust": "🤢", "surprise": "😲", "neutral": "😐"
}

# Main chat window
st.title("📱 Emotion Chat App")

if st.session_state.current_session:
    # Display messages
    for chat in st.session_state.sessions[st.session_state.current_session]:
        with st.chat_message("user"):
            st.markdown(f"**You:** {chat['text']} \n\n _(lang: {chat['lang']}, translated: {chat['translation']})_")
        with st.chat_message("assistant"):
            st.markdown(f"{chat['emoji']} **{chat['emotion']}** (conf: {chat['confidence']:.2f})")

    # Input box
    user_input = st.chat_input("Type a message...")
    if user_input:
        # Detect & translate
        detected = translator.detect(user_input).lang
        translated = translator.translate(user_input, dest="en").text if detected != "en" else user_input

        # Emotion detection
        result = emotion_analyzer(translated)[0]
        emotion, score = result["label"], result["score"]
        emoji = emoji_map.get(emotion, "❓")

        # Save chat entry
        chat_entry = {
            "text": user_input,
            "lang": detected,
            "translation": translated,
            "emotion": emotion,
            "emoji": emoji,
            "confidence": score
        }
        st.session_state.sessions[st.session_state.current_session].append(chat_entry)
        save_sessions(st.session_state.sessions)

        # Show immediately
        with st.chat_message("user"):
            st.markdown(f"**You:** {user_input} \n\n _(lang: {detected}, translated: {translated})_")
        with st.chat_message("assistant"):
            st.markdown(f"{emoji} **{emotion}** (conf: {score:.2f})")

else:
    st.info("👉 Create or select a session from the sidebar to start chatting.")
