# agent.py
import os
# This line hides the tokenizer parallelism warning
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
import json

# --- Imports for RAG (Task 1) ---
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

# --- Imports for Agent & Tools (Tasks 2, 3) ---
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Use create_agent present in your langchain version
from langchain.agents import create_agent

# --- 1. Load Environment & LLM ---
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env file.")

llm = ChatOpenAI(
    openai_api_key=OPENAI_API_KEY,
    model_name="gpt-3.5-turbo",
    temperature=0
)

# --- 2. Setup the Retriever (for the Q&A tool) ---
print("Loading document and building retriever...")
loader = TextLoader("report.txt")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

print("Loading embedding model (all-MiniLM-L6-v2)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
print("Retriever ready.")


# --- 3. Define Our Tools ---

@tool
def general_q_and_a_tool(query: str) -> dict:
    """
    Use this tool for simple, general questions about the company, its products,
    or its *own* market share. For example: 'What is Automata Pro?' or 
    'What is Innovate Inc's market share?'
    Returns a dict: {"output": "<answer text>"}
    """
    print(f"\n--- Using Q&A Tool for: '{query}' ---")
    qa_template = """
Answer the user's question based ONLY on the following context.
If the answer is not in the context, say "I don't have that information in the provided document."

Context:
{context}

Question:
{question}
"""
    qa_prompt = PromptTemplate.from_template(qa_template)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | qa_prompt
        | llm
    )

    response = rag_chain.invoke(query)
    text = getattr(response, "content", str(response))
    return {"output": text}


@tool
def market_research_findings_tool(query: str) -> dict:
    """
    Use this tool when the user asks for 'findings', 'analysis', 'summary', 
    'SWOT', 'opportunities', or 'threats'. This tool summarizes 
    the entire document's key points.
    Returns a dict: {"output": "<summary text>"}
    """
    print(f"\n--- Using Summary Tool for: '{query}' ---")
    full_text = " ".join([d.page_content for d in documents])

    summary_template = """
You are a professional market analyst. Based on the *entire document* provided,
give a detailed answer to the user's request: '{query}'.

Full Document Text:
{full_text}
"""
    summary_prompt = PromptTemplate.from_template(summary_template)

    summary_chain = summary_prompt | llm
    response = summary_chain.invoke({"query": query, "full_text": full_text})
    text = getattr(response, "content", str(response))
    return {"output": text}


class CompetitorInfo(BaseModel):
    competitor_name: str = Field(description="Competitor company name")
    market_share_percent: float = Field(description="Market share percent")


class CompetitorList(BaseModel):
    competitors: list[CompetitorInfo]


@tool
def structured_data_extraction_tool(query: str) -> dict:
    """
    Use this tool *only* when the user asks to 'extract' or 'list' 
    *competitors* and their market share. This tool is specifically
    for getting a JSON list of competitor data.
    """
    print(f"\n--- Using Extraction Tool for: '{query}' ---")
    full_text = " ".join([d.page_content for d in documents])

    structured_llm = llm.with_structured_output(CompetitorList)

    extraction_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert data extraction assistant. Output only JSON matching the schema."),
        ("human",
         f"Parse the following document and extract the requested information. "
         f"If the document doesn't contain the info, return an empty list. "
         f"User Request: '{query}'\n\nDocument:\n{full_text}"
        )
    ])

    extraction_chain = extraction_prompt | structured_llm
    response = extraction_chain.invoke({})

    # Use model_dump() which is the Pydantic v2 successor to .dict()
    if hasattr(response, "model_dump"):
        out = response.model_dump()
        return {"output": out}
    if isinstance(response, dict):
        return {"output": response}
    return {"output": str(response)}


# --- 4. Agent (router) setup ---

tools = [
    general_q_and_a_tool,
    market_research_findings_tool,
    structured_data_extraction_tool
]

agent_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI market analyst. You have access to three tools. "
               "Based on the user's query, choose the single best tool to answer it. "
               "Do not make up information. Use the tools provided."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# create_agent signature varies across micro-versions; try both common forms
try:
    # Most common form for recent langchain
    agent = create_agent(llm=llm, tools=tools, prompt=agent_prompt)
except TypeError:
    # Fallback for slightly older versions
    agent = create_agent(llm, tools)

print("Agent created via create_agent().")


# --- Result normalizer and robust invoker ---
def _normalize_agent_result(result):
    """
    Normalize different agent return shapes to a friendly output.
    """
    # 1) dict with explicit 'output'
    if isinstance(result, dict) and "output" in result:
        return result["output"]

    # 2) dict containing 'messages' (langchain/langgraph run result)
    if isinstance(result, dict) and "messages" in result:
        msgs = result["messages"]
        for m in reversed(msgs):
            if isinstance(m, dict) and "content" in m and m["content"]:
                txt = m["content"]
                try:
                    parsed = json.loads(txt)
                    if isinstance(parsed, dict) and "output" in parsed:
                        return parsed["output"]
                    return parsed
                except Exception:
                    return txt
            if hasattr(m, "content") and getattr(m, "content"):
                return getattr(m, "content")
        return msgs

    # 3) object with .content attribute
    if hasattr(result, "content") and getattr(result, "content"):
        return getattr(result, "content")

    # 4) pydantic-like or model_dump()
    if hasattr(result, "model_dump"):
        try:
            out = result.model_dump()
            if isinstance(out, dict) and "output" in out:
                return out["output"]
            return out
        except Exception:
            pass

    # 5) plain dict fallback
    if isinstance(result, dict):
        return result

    # 6) fallback to string
    return str(result)


def run_agent(query: str):
    """
    Robust invocation wrapper that tries common input shapes and returns clean output.
    """
    last_exc = None

    # Try 1: messages array (OpenAI Chat-like)
    try:
        payload = {"messages": [{"role": "user", "content": query}]}
        result = agent.invoke(payload)
        # print("Agent invoked with shape: messages") # Optional: for debugging
        return _normalize_agent_result(result)
    except Exception as e:
        last_exc = e

    # Try 2: input + chat_history
    try:
        payload = {"input": query, "chat_history": [{"role": "user", "content": query}]}
        result = agent.invoke(payload)
        # print("Agent invoked with shape: input + chat_history") # Optional: for debugging
        return _normalize_agent_result(result)
    except Exception as e:
        last_exc = e

    # Try 3: simple dict with 'input'
    try:
        payload = {"input": query}
        result = agent.invoke(payload)
        # print("Agent invoked with shape: input") # Optional: for debugging
        return _normalize_agent_result(result)
    except Exception as e:
        last_exc = e

    # Try 4: plain string fallback
    try:
        result = agent.invoke(query)
        # print("Agent invoked with shape: plain string") # Optional: for debugging
        return _normalize_agent_result(result)
    except Exception as e:
        last_exc = e

    return f"All invocation attempts failed. Last error: {last_exc}"



# --- 5. CLI / tests ---
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("AI Market Analyst Agent (Multi-Tool) is ready.")
    print("Type 'exit' to quit.")
    print("=" * 50 + "\n")

    print("--- Running Test Queries ---")

    query1 = "What is Innovate Inc's market share?"
    print(f"Test Query 1: {query1}")
    print("Agent Answer:", run_agent(query1))
    print("-" * 20)

    query2 = "What are the company's opportunities?"
    print(f"Test Query 2: {query2}")
    print("Agent Answer:", run_agent(query2))
    print("-" * 20)

    query3 = "Extract all competitors and their market share."
    print(f"Test Query 3: {query3}")
    print("Agent Answer:", run_agent(query3))
    print("-" * 20)

    print("\n--- Test Queries Complete. You can now chat live: ---")

    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break

        print("\nAI Analyst:")
        print(run_agent(query))
        print("\n" + "-" * 50 + "\n")