from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model = "gemini-3.5-flash")

result  = model.invoke("tell me about poet wordsworth.")

print(result)
print("-----------------------RESPONSE------------------------")
print(result.content)

