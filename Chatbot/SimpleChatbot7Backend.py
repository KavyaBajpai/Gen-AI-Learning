from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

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

app = FastAPI(title="Educational Chatbot API")

sessions = {}


class ChatRequest(BaseModel):
    session_id: str
    message: str


class Message(BaseModel):
    role: str
    content: str


class SessionInfo(BaseModel):
    session_id: str
    summary: str
    history_tokens: int
    max_history_tokens: int
    messages: list[Message]


def get_session(session_id):
    if session_id not in sessions:
        sessions[session_id] = {"chat_history": [], "summary": "None yet.", "display_messages": []}
    return sessions[session_id]


def summarize_if_needed(session):
    if count_tokens_approximately(session["chat_history"]) <= MAX_HISTORY_TOKENS:
        return
    recent = trim_messages(
        session["chat_history"],
        max_tokens=KEEP_RECENT_TOKENS,
        strategy="last",
        token_counter=count_tokens_approximately,
        start_on="human",
    )
    old = session["chat_history"][:len(session["chat_history"]) - len(recent)]
    session["summary"] = summary_chain.invoke({"summary": session["summary"], "messages": get_buffer_string(old)})
    session["chat_history"] = recent


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest):
    session = get_session(request.session_id)

    def generate():
        answer = ""
        for chunk in chain.stream({
            "summary": session["summary"],
            "chat_history": session["chat_history"],
            "user_input": request.message,
        }):
            answer += chunk
            yield chunk

        session["chat_history"].append(HumanMessage(content=request.message))
        session["chat_history"].append(AIMessage(content=answer))
        session["display_messages"].append({"role": "user", "content": request.message})
        session["display_messages"].append({"role": "assistant", "content": answer})
        summarize_if_needed(session)

    return StreamingResponse(generate(), media_type="text/plain")


@app.get("/sessions/{session_id}", response_model=SessionInfo)
def session_info(session_id: str):
    session = get_session(session_id)
    return SessionInfo(
        session_id=session_id,
        summary=session["summary"],
        history_tokens=count_tokens_approximately(session["chat_history"]),
        max_history_tokens=MAX_HISTORY_TOKENS,
        messages=session["display_messages"],
    )


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    del sessions[session_id]
    return {"status": "cleared"}
