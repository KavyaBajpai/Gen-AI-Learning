from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model = 'gpt-4', temperature = 1, max_completion_tokens = 10)

# temperature is the creativity parameter. 
# value ranges between 0 to about 2.

# max completion tokens is the maximum no of tokens / words that should be there in the response
# tokens are roughly words
result = model.invoke("tell me about rudyard kipling.")

print(result)

# here the result is like an object with key value pairs
# some keys are - content, token usage, model names, cache read etc.

print(result.content)

# content holds the real response of the chat model.