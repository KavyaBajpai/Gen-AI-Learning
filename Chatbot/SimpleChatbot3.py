from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_ollama import ChatOllama


llm = ChatOllama(
    model = "llama3.2"
)

user_topic = input("Which topic do you want to learn about? ")

prompt = ChatPromptTemplate.from_template("""You are an educational agent. 
You have to introduce the user to the topic: {user_topic}. Tell them in brief about the history of the topic and return 5 facts and 2 related topics.""")

chain = prompt | llm | StrOutputParser()

llm_answer = chain.invoke({"user_topic": user_topic})

print(llm_answer)

