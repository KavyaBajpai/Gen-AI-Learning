from langchain_ollama import ChatOllama


llm = ChatOllama(
    model = "llama3.2"
)

user_query = input("Hi! Your LLama is here to answer questions for you.")

llm_response = llm.invoke(user_query)

llm_answer = llm_response.content

print(llm_answer)