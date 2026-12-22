import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from groq import APIConnectionError, APIStatusError, AuthenticationError


st.set_page_config(
    page_title="SANTA AI",
    page_icon="🤖",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def create_groq_client():
    if not GROQ_API_KEY:
        return None
    return Groq(api_key=GROQ_API_KEY)


def get_error_message(error):
    if isinstance(error, AuthenticationError):
        return "Your Groq API key is invalid or has expired."
    if isinstance(error, APIConnectionError):
        return "Unable to connect to Groq. Check your internet connection."
    if isinstance(error, APIStatusError):
        status = getattr(error, "status_code", "unknown")
        return f"Groq returned an API error (status {status})."
    return "An unexpected error occurred while contacting Groq."


st.markdown(
    """
    <style>
    .block-container {
        max-width: 900px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 14px;
        margin-bottom: 10px;
    }
    .welcome {
        text-align: center;
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 16px;
        padding: 24px;
        margin: 20px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🤖 SANTA AI")
st.caption("A simple AI assistant powered by Groq")

if "conversations" not in st.session_state:
    first_chat_id = str(uuid.uuid4())
    existing_messages = st.session_state.get("messages", [])
    st.session_state.conversations = {
        first_chat_id: {
            "title": "New Chat",
            "messages": existing_messages,
        }
    }
    st.session_state.active_chat = first_chat_id

if "active_chat" not in st.session_state:
    st.session_state.active_chat = next(iter(st.session_state.conversations))

with st.sidebar:
    st.header("Chat History")

    if st.button("＋ New Chat", use_container_width=True):
        new_chat_id = str(uuid.uuid4())
        st.session_state.conversations[new_chat_id] = {
            "title": "New Chat",
            "messages": [],
        }
        st.session_state.active_chat = new_chat_id
        st.rerun()

    for chat_id in reversed(list(st.session_state.conversations)):
        conversation = st.session_state.conversations[chat_id]
        button_label = f"💬 {conversation['title']}"

        if st.button(
            button_label,
            key=f"chat_{chat_id}",
            use_container_width=True,
        ):
            st.session_state.active_chat = chat_id
            st.rerun()

    st.divider()

    if st.button("🗑️ Clear Current Chat", use_container_width=True):
        active_conversation = st.session_state.conversations[
            st.session_state.active_chat
        ]
        active_conversation["messages"] = []
        active_conversation["title"] = "New Chat"
        st.rerun()

active_conversation = st.session_state.conversations[
    st.session_state.active_chat
]
messages = active_conversation["messages"]

if not GROQ_API_KEY:
    st.error(
        "Groq API key not found. Add GROQ_API_KEY to the `.env` file."
    )
    st.stop()

client = create_groq_client()

if not messages:
    st.markdown(
        """
        <div class="welcome">
            <h2>Welcome! 👋</h2>
            <p>Ask me a question and I will help you with a clear, useful answer.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_message = st.chat_input("Ask a question...")

if user_message:
    user_message = user_message.strip()

    if not user_message:
        st.warning("Please enter a question.")
    else:
        messages.append(
            {"role": "user", "content": user_message}
        )

        if active_conversation["title"] == "New Chat":
            short_title = user_message[:30]
            if len(user_message) > 30:
                short_title += "..."
            active_conversation["title"] = short_title

        with st.chat_message("user"):
            st.markdown(user_message)

        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                try:
                    groq_messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are a helpful, friendly AI assistant. "
                                "Answer clearly and accurately."
                            ),
                        },
                        *messages,
                    ]

                    response = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=groq_messages,
                        temperature=0.7,
                        max_completion_tokens=2048,
                    )

                    ai_response = response.choices[0].message.content
                    if not ai_response:
                        ai_response = "I could not generate a response. Please try again."

                    st.markdown(ai_response)
                    messages.append(
                        {"role": "assistant", "content": ai_response}
                    )
                    st.rerun()

                except (AuthenticationError, APIConnectionError, APIStatusError) as error:
                    st.error(get_error_message(error))
                    messages.pop()
                except Exception:
                    st.error(
                        "Unable to generate a response. "
                        "Please check the API key, model name, and internet connection."
                    )
                    messages.pop()
