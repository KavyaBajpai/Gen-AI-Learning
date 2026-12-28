from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


model = ChatOpenAI()

# 1st prompt -> detailed report
template1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

# 2nd prompt -> summary
template2 = PromptTemplate(
    template='Write a 5 line summary on the following text. /n {text}',
    input_variables=['text']
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic':'black hole'})

print(result)

# here 2 concepts have been mixed- chains and parser. chain is helping us send the output from prev step to the next step.
# and the parser is the one that is extracting the real text content in the output.
# string parser has only the task of taking out the result.content value from the entire result that the models return which also has a lot of other 
# metadata.
# if we did not use parser, then we would have to store the result of both the model invokes in variables and then use them in next step.
