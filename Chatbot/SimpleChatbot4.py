from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama

class response_structure(BaseModel):
   history: str
   facts: list[str] = Field(description="3 facts about the topic")
   related_topics: list[str] = Field(description="2 related topics")
   easeOfLearning: int = Field(description="An ease of learning score depicting how easy the topic is to learn. 1 being easiest and 10 being toughest.",gt=0, lt=11)


# parser = PydanticOutputParser(pydantic_object = response_structure)

prompt = ChatPromptTemplate.from_template("""You are an educational agent. 
You have to introduce the user to the topic: {user_topic}. Tell them in brief about the history of the topic and return 3 facts and 2 related topics. Also return an ease of learning score for this topic if the user wants to master it.""")

llm = ChatOllama(model="llama3.2")
structured_llm = llm.with_structured_output(response_structure)

user_topic = input("Which topic do you want to learn about? ")

prompt = ChatPromptTemplate.from_template("""You are an educational agent. 
You have to introduce the user to the topic: {user_topic}. Tell them in brief about the history of the topic and return 3 facts and 2 related topics. Also return an ease of learning score for this topic if the user wants to master it""")

chain = prompt | structured_llm
# the model is constrained to the format.
# model is froced to generate response only in this format. the schema is 
# sent to the model separately
# LangChain checks the JSON against your Pydantic model and returns the object.

# chain = prompt | llm | parser 
# you ask, then check.
# model reutrns an answer that conians JSON which tries to follow the schema. fields could be 
# left out, extra infoo, string texts could be added. the parser will the capture the JSON from
# the response and validate against defined schema
# The prompt has to include {format_instructions}. That will essentially include text like "Reply in JSON matching this schema: ..." in the prompt.

llm_answer = chain.invoke({"user_topic": user_topic})

print(llm_answer)

