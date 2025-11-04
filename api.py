"""
FastAPI Application for AI Market Analyst
Provides REST API endpoints for the three tools: Q&A, Summarize, Extract
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Any
import os
from dotenv import load_dotenv
from main import MarketAnalystAgent

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="AI Market Analyst API",
    description="API for market research document analysis with Q&A, summarization, and data extraction",
    version="1.0.0"
)

# Initialize agent
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise Exception("OPENAI_API_KEY not found in environment variables")

agent = MarketAnalystAgent(api_key)

# Load document on startup
with open("report.txt", "r") as f:
    DOCUMENT_TEXT = f.read()

agent.ingest_document(DOCUMENT_TEXT)

# Request models
class QueryRequest(BaseModel):
    query: str
    tool: Optional[str] = None  # 'qa', 'summarize', 'extract', or None for auto-routing

class QARequest(BaseModel):
    question: str

class SummarizeRequest(BaseModel):
    query: str

class ExtractRequest(BaseModel):
    query: str


# API Endpoints

@app.get("/")
def read_root():
    """Root endpoint with API information."""
    return {
        "message": "AI Market Analyst API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "/query": "Process query with autonomous routing",
            "/qa": "Q&A endpoint",
            "/summarize": "Summarization endpoint",
            "/extract": "Data extraction endpoint",
            "/health": "Health check",
            "/docs": "Interactive API documentation"
        }
    }

@app.post("/query")
def process_query(request: QueryRequest):
    """
    Process a query with autonomous tool routing.
    
    The agent will automatically determine whether to use Q&A, 
    Summarize, or Extract based on the query content.
    
    Example:
    {
        "query": "What is Innovate Inc's market share?",
        "tool": null
    }
    """
    try:
        result = agent.process_query(request.query, request.tool)
        return {
            "query": request.query,
            "result": result,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/qa")
def qa_endpoint(request: QARequest):
    """
    Q&A Tool: Answer specific questions about the document.
    
    Example:
    {
        "question": "What is Innovate Inc's market share?"
    }
    """
    try:
        answer = agent.qa_tool(request.question)
        return {
            "question": request.question,
            "answer": answer,
            "tool": "qa",
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/summarize")
def summarize_endpoint(request: SummarizeRequest):
    """
    Summarization Tool: Analyze and summarize market research findings.
    
    Example:
    {
        "query": "Summarize the competitive landscape"
    }
    """
    try:
        summary = agent.summarize_tool(request.query)
        return {
            "query": request.query,
            "summary": summary,
            "tool": "summarize",
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/extract")
def extract_endpoint(request: ExtractRequest):
    """
    Data Extraction Tool: Extract structured data as JSON.
    
    Example:
    {
        "query": "Extract all competitors with their market shares"
    }
    """
    try:
        data = agent.extract_tool(request.query)
        return {
            "query": request.query,
            "extracted_data": data,
            "tool": "extract",
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "agent_initialized": agent is not None,
        "chunks_loaded": len(agent.chunks) > 0,
        "total_chunks": len(agent.chunks)
    }


if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Starting AI Market Analyst API...")
    print("📖 API Documentation: http://localhost:8000/docs")
    print("🏥 Health Check: http://localhost:8000/health\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)