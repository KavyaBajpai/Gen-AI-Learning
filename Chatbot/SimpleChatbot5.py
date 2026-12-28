from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

from langchain_ollama import ChatOllama


llm = ChatOllama(model="llama3.2")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an educational agent. Help the user learn about the topics they ask about."),
    MessagesPlaceholder("chat_history"),
    ("human", "{user_input}"),
])

chain = prompt | llm | StrOutputParser()

chat_history = []

while True:
    user_input = input("You: ")
    if user_input.lower() in ("exit", "quit"):
        break

    answer = chain.invoke({"chat_history": chat_history, "user_input": user_input})
    print("Bot:", answer)

    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=answer))
