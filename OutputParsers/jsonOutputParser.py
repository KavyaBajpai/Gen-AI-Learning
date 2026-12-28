from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

# Define the model
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()

template = PromptTemplate(
    template='Give me name, age and location of a {fictional character}. \n {format_instruction}',
    input_variables=['fictional character'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

# prompt = template.format()

prompt = template.invoke(["harry potter character"]) 

# now prompt holds the entire prompt which also contains the instruction for llm to return a json object. 

# parser.get_format_instruction() is simply a function that is returning an additional text saying - return a json object and adding it to our main prompt.

# what keys will be present in the final output still depends on the llm's understanding.

# we are calling the format_instruction as a partial variable because it is not provided by the user; it doesnt get populated at the run time- it is getting populated at the 
# moment before runtime hence a partial variable.

# instead of doing this complex task of get_format_instruction, it might seem easier to simply add the line "return json object" in the prompt itself, but doing it like this 
# maintains consistency as other parsers will also need this type of call.

# print(prompt)

# prompt is -- 
# Give me name, age and location of a fictional character. 
#  Return a JSON object.

result = model.invoke(prompt)
# raw result from model.

final_result = parser.parse(result.content)
print(final_result)
# parsed result - looks like an object with key value pairs

# other way of doing same thing without storing result of each step is by using chains.

# chain = template | model | parser

# result = chain.invoke({'topic':'black hole'})

# print(result)

# CONS OF JSON O. P
# here we cannot define any proper json schema; the structure of the output depends on the understanding of the llm itself.