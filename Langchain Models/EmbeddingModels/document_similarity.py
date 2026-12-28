from langchain_openai import OpenAIEmbeddings
from dotnev import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity


import numpy as np

load_dotenv()

embedding = OpenAIEmbeddings(model = "text-embedding-3-large", dimensions = 300)

document = [ "", ""]

query = "tell me about "