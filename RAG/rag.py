
# 1. Document loader
# 2. Chunking
# 3. Embeddings
# 4. Retriever
# 5. Generator

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

# Step 1: Load documents
loader = TextLoader("data/notes.txt", encoding="utf-8")
documents = loader.load()

print(f"Documents loaded: {len(documents)}")

# Step 2: Split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
)
chunks = splitter.split_documents(documents)

print(f"Chunks created: {len(chunks)}")

# Step 3: Generate embeddings locally
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 4: Create vector store and retriever
vectorStore = FAISS.from_documents(chunks, embeddings)

retriever = vectorStore.as_retriever(
    search_kwargs={"k": 3}
)

# Step 5: Initialize TinyLlama through Ollama
llm = ChatOllama(
    model="tinyllama",
    temperature=0,
)

# Step 6: Generate an answer
def generate_answer(context, question):
    prompt = f"""
You are a question-answering assistant.
Answer using only the supplied context.
If the answer is absent, say you don't know.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)
    return response.content


# Step 7: Connect retrieval and generation
def ask_question(question):
    retrieved_docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    answer = generate_answer(context, question)

    return answer, retrieved_docs


# Step 8: Run the question-answering loop
if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (or 'exit'): ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        answer, sources = ask_question(question)

        print("\nAnswer:", answer)
        print("\nRetrieved chunks:")

        for i, doc in enumerate(sources, 1):
            print(f"\nChunk {i}:")
            print(doc.page_content)
