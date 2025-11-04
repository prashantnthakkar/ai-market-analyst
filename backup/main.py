import os
from dotenv import load_dotenv

# --- Import LangChain components ---
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

# 1. Load Environment Variables (for the API key)
# This looks for your .env file
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Simple check to make sure the key loaded
if not OPENAI_API_KEY:
    print("Error: OPENAI_API_KEY not found. Make sure you have a .env file with your key.")
    exit()

# 2. Load the Document
try:
    loader = TextLoader("report.txt")
    documents = loader.load()
except FileNotFoundError:
    print("Error: report.txt file not found. Make sure it's in the same folder.")
    exit()

# 3. Setup the Embedding Model
# This model runs 100% locally on your machine.
print("Loading embedding model (all-MiniLM-L6-v2)...")
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. Create the Vector Database (ChromaDB)
# This splits the document, embeds the chunks, and stores them in Chroma.
# We are using an in-memory db for simplicity.
print("Creating vector database...")
vectorstore = Chroma.from_documents(
    documents=documents, 
    embedding=embeddings
)

# 5. Create a Retriever
# This object "retrieves" the most relevant document chunks for a query.
retriever = vectorstore.as_retriever(search_kwargs={"k": 2}) # k=2 means get top 2 chunks

# 6. Define the LLM (Language Model)
# We will use gpt-3.5-turbo for speed and low cost.
llm = ChatOpenAI(openai_api_key=OPENAI_API_KEY, model_name="gpt-3.5-turbo", temperature=0)

# 7. Define the Prompt Template
# This controls how the AI will answer.
template = """
You are a helpful AI market analyst assistant.
Answer the user's question based ONLY on the following context.
Do not use any information outside of this context. If the answer is not in the context, say "I don't have that information in the provided document."

Context:
{context}

Question:
{question}

Answer:
"""
prompt = PromptTemplate.from_template(template)

# 8. Create the RAG Chain
# This is the full pipeline that connects all the pieces.
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)

# --- This part runs the code ---
if __name__ == "__main__":
    print("\n" + "="*50)
    print("AI Market Analyst is ready. Ask a question (type 'exit' to quit):")
    print("="*50 + "\n")
    
    while True:
        query = input("You: ")
        if query.lower() == 'exit':
            break
        
        # This "invokes" the chain and gets a response
        try:
            response = chain.invoke(query)
            
            print("\nAI Analyst:")
            print(response.content)
            print("\n" + "-"*50 + "\n")
        
        except Exception as e:
            print(f"\nAn error occurred: {e}")
            print("\n" + "-"*50 + "\n")

            