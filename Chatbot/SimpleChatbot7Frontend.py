import uuid

import requests
import streamlit as st


BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Educational Chatbot")
st.title("Educational Chatbot")

if "session_id" not in st.session_state:
    st.session_state.session_id = st.query_params.get("session_id") or str(uuid.uuid4())
    st.query_params["session_id"] = st.session_state.session_id

session_id = st.session_state.session_id

try:
    info = requests.get(f"{BACKEND_URL}/sessions/{session_id}", timeout=10).json()
except requests.exceptions.ConnectionError:
    st.error(f"Cannot reach the backend at {BACKEND_URL}. Is it running?")
    st.stop()

with st.sidebar:
    st.subheader("Memory")
    st.caption(f"History tokens: ~{info['history_tokens']} / {info['max_history_tokens']}")
    st.write("**Summary:**", info["summary"])
    if st.button("Clear chat"):
        requests.delete(f"{BACKEND_URL}/sessions/{session_id}", timeout=10)
        st.rerun()

for message in info["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


def stream_reply(message):
    with requests.post(
        f"{BACKEND_URL}/chat",
        json={"session_id": session_id, "message": message},
        stream=True,
        timeout=300,
    ) as response:
        response.raise_for_status()
        response.encoding = "utf-8"
        for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
            yield chunk


user_input = st.chat_input("Ask me about any topic...")

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        st.write_stream(stream_reply(user_input))

    st.rerun()
