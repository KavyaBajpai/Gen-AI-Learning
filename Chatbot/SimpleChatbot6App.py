import streamlit as st

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, trim_messages, get_buffer_string
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama


MAX_HISTORY_TOKENS = 1000
KEEP_RECENT_TOKENS = 400

llm = ChatOllama(model="llama3.2")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an educational agent. Help the user learn about the topics they ask about.\n\nSummary of the earlier conversation:\n{summary}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{user_input}"),
])

summary_prompt = ChatPromptTemplate.from_messages([
    ("system", "Summarize the conversation in a few sentences. Merge it with the existing summary. Keep names, topics and key facts."),
    ("human", "Existing summary:\n{summary}\n\nNew messages:\n{messages}"),
])

chain = prompt | llm | StrOutputParser()
summary_chain = summary_prompt | llm | StrOutputParser()

st.set_page_config(page_title="Educational Chatbot")
st.title("Educational Chatbot")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
    st.session_state.summary = "None yet."
    st.session_state.display_messages = []

with st.sidebar:
    st.subheader("Memory")
    st.caption(f"History tokens: ~{count_tokens_approximately(st.session_state.chat_history)} / {MAX_HISTORY_TOKENS}")
    st.write("**Summary:**", st.session_state.summary)
    if st.button("Clear chat"):
        st.session_state.clear()
        st.rerun()

for role, content in st.session_state.display_messages:
    with st.chat_message(role):
        st.markdown(content)

user_input = st.chat_input("Ask me about any topic...")

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        answer = st.write_stream(chain.stream({
            "summary": st.session_state.summary,
            "chat_history": st.session_state.chat_history,
            "user_input": user_input,
        }))

    st.session_state.display_messages.append(("user", user_input))
    st.session_state.display_messages.append(("assistant", answer))

    st.session_state.chat_history.append(HumanMessage(content=user_input))
    st.session_state.chat_history.append(AIMessage(content=answer))

    if count_tokens_approximately(st.session_state.chat_history) > MAX_HISTORY_TOKENS:
        recent = trim_messages(
            st.session_state.chat_history,
            max_tokens=KEEP_RECENT_TOKENS,
            strategy="last",
            token_counter=count_tokens_approximately,
            start_on="human",
        )
        old = st.session_state.chat_history[:len(st.session_state.chat_history) - len(recent)]
        with st.spinner("Summarizing older messages..."):
            st.session_state.summary = summary_chain.invoke({
                "summary": st.session_state.summary,
                "messages": get_buffer_string(old),
            })
        st.session_state.chat_history = recent

    st.rerun()
