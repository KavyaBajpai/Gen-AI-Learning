from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, trim_messages, get_buffer_string
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.output_parsers import StrOutputParser, 
from pydantic import BaseModel, Field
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

chat_history = []
summary = "None yet."

while True:
    user_input = input("You: ")
    if user_input.lower() in ("exit", "quit"):
        break

    answer = chain.invoke({"summary": summary, "chat_history": chat_history, "user_input": user_input})
    print("Bot:", answer)

    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=answer))

    if count_tokens_approximately(chat_history) > MAX_HISTORY_TOKENS:
        recent = trim_messages(
            chat_history,
            max_tokens=KEEP_RECENT_TOKENS,
            strategy="last",
            token_counter=count_tokens_approximately,
            start_on="human",
        )
        old = chat_history[:len(chat_history) - len(recent)]
        summary = summary_chain.invoke({"summary": summary, "messages": get_buffer_string(old)})
        chat_history = recent
