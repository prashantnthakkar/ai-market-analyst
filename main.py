"""
AI Market Analyst - Main Application
This agent performs Q&A, summarization, and data extraction on market research documents.
"""

import os
import json
import numpy as np
from typing import Dict, Any, List
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

class MarketAnalystAgent:
    def __init__(self, api_key: str):
        """Initialize the agent with OpenAI API key."""
        self.client = OpenAI(api_key=api_key)
        self.chunks = []
        self.embeddings = []
        
        print("✅ Agent initialized successfully!")
    
    def ingest_document(self, document_text: str):
        """
        Ingest and process the market research document.
        
        Chunking Strategy:
        - Chunk size: 700 characters
        - Overlap: 70 characters (10% of chunk size)
        - Why: Balances context preservation with retrieval precision.
          700 chars captures complete concepts, while 10% overlap
          ensures important information at chunk boundaries isn't lost.
        """
        print("📄 Processing document...")
        
        # Fixed chunk size with overlap
        chunk_size = 700
        chunk_overlap = 70  # 10% of chunk_size
        
        # Split document into chunks
        chunks = []
        start = 0
        doc_length = len(document_text)
        
        while start < doc_length:
            # Get chunk from start to start + chunk_size
            end = min(start + chunk_size, doc_length)
            chunk = document_text[start:end]
            
            # Only add non-empty chunks
            if chunk.strip():
                chunks.append(chunk.strip())
            
            # Move start position (with overlap)
            start += chunk_size - chunk_overlap
        
        self.chunks = chunks
        print(f"✂️  Created {len(self.chunks)} chunks (size: {chunk_size} chars, overlap: {chunk_overlap} chars)")
        
        # Create embeddings for each chunk
        print("🔢 Creating embeddings...")
        for chunk in self.chunks:
            response = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=chunk
            )
            self.embeddings.append(response.data[0].embedding)
        
        print("✅ Document ingested and indexed!")
    
    def retrieve_relevant_chunks(self, query: str, k: int = 3) -> List[str]:
        """
        Retrieve top k relevant chunks for a query using cosine similarity.
        
        Args:
            query: User's question or request
            k: Number of chunks to retrieve (default: 3)
        
        Returns:
            List of most relevant text chunks
        """
        # Get query embedding
        query_response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=query
        )
        query_embedding = query_response.data[0].embedding
        
        # Calculate similarities between query and all chunks
        similarities = cosine_similarity(
            [query_embedding],
            self.embeddings
        )[0]
        
        # Get indices of top k most similar chunks
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        return [self.chunks[i] for i in top_indices]
    
    def route_query(self, query: str) -> str:
        """
        Autonomous routing: Determine which tool to use based on query.
        
        Returns: 'qa', 'summarize', or 'extract'
        """
        routing_prompt = f"""Analyze this user query and determine which tool should handle it.

Query: "{query}"

Tools:
1. "qa" - For specific questions about the document (who, what, when, where, why, how)
2. "summarize" - For requests to summarize, analyze, or provide overview of findings
3. "extract" - For requests to extract structured data, lists, or specific data points in JSON format

Respond with ONLY one word: qa, summarize, or extract

Tool:"""

        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": routing_prompt}],
            temperature=0
        )
        
        tool = response.choices[0].message.content.strip().lower()
        
        # Validate response
        if tool not in ['qa', 'summarize', 'extract']:
            tool = 'qa'  # Default fallback
        
        print(f"🤖 Routing to: {tool.upper()} tool")
        return tool
    
    def qa_tool(self, question: str) -> str:
        """
        Tool 1: General Q&A
        Answer specific questions about the document using RAG.
        """
        if not self.chunks:
            return "Error: Document not ingested. Please load a document first."
        
        # Retrieve relevant chunks
        relevant_chunks = self.retrieve_relevant_chunks(question)
        context = "\n\n".join(relevant_chunks)
        
        # Create QA prompt
        qa_prompt = f"""Use the following context from a market research document to answer the question.
If you cannot find the answer in the context, say "I cannot find this information in the document."

Context:
{context}

Question: {question}

Answer:"""
        
        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": qa_prompt}],
            temperature=0
        )
        
        return response.choices[0].message.content
    
    def summarize_tool(self, query: str) -> str:
        """
        Tool 2: Market Research Findings Summarization
        Provide comprehensive analysis and summaries.
        """
        if not self.chunks:
            return "Error: Document not ingested. Please load a document first."
        
        # Retrieve relevant chunks
        relevant_chunks = self.retrieve_relevant_chunks(query)
        context = "\n\n".join(relevant_chunks)
        
        # Create summarization prompt
        summary_prompt = f"""You are a market research analyst. Based on the following context from a market research report, provide a comprehensive analysis.

Context:
{context}

User Request: {query}

Provide a clear, structured analysis addressing the user's request. Include key insights, data points, and strategic implications where relevant.

Analysis:"""
        
        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": summary_prompt}],
            temperature=0
        )
        
        return response.choices[0].message.content
    
    def extract_tool(self, query: str) -> Dict[str, Any]:
        """
        Tool 3: Structured Data Extraction
        Extract specific data points and return as JSON.
        
        Prompt Design for Reliable JSON:
        - Explicitly request JSON format only
        - Provide clear instructions
        - Use strict parsing with error handling
        - Clean markdown code blocks if present
        """
        if not self.chunks:
            return {"error": "Document not ingested. Please load a document first."}
        
        # Retrieve relevant chunks
        relevant_chunks = self.retrieve_relevant_chunks(query)
        context = "\n\n".join(relevant_chunks)
        
        # Create extraction prompt with strict JSON formatting
        extract_prompt = f"""Extract structured data from the following market research document context.

Context:
{context}

User Request: {query}

Return ONLY a valid JSON object with the extracted information. Do not include any text before or after the JSON.
Use clear key names and organize the data logically.

JSON:"""
        
        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": extract_prompt}],
            temperature=0
        )
        
        # Parse JSON response
        try:
            # Clean response (remove markdown code blocks if present)
            clean_response = response.choices[0].message.content.strip()
            if clean_response.startswith("```json"):
                clean_response = clean_response[7:]
            if clean_response.startswith("```"):
                clean_response = clean_response[3:]
            if clean_response.endswith("```"):
                clean_response = clean_response[:-3]
            clean_response = clean_response.strip()
            
            data = json.loads(clean_response)
            return data
        except json.JSONDecodeError:
            return {
                "error": "Failed to parse JSON",
                "raw_response": response.choices[0].message.content
            }
    
    def process_query(self, query: str, tool: str = None) -> Any:
        """
        Process a query using autonomous routing or specified tool.
        
        Args:
            query: User's question or request
            tool: Optional - specify 'qa', 'summarize', or 'extract'. 
                  If None, agent will auto-route.
        """
        # Auto-route if no tool specified
        if tool is None:
            tool = self.route_query(query)
        
        # Execute appropriate tool
        if tool == 'qa':
            return self.qa_tool(query)
        elif tool == 'summarize':
            return self.summarize_tool(query)
        elif tool == 'extract':
            return self.extract_tool(query)
        else:
            return "Error: Invalid tool specified. Use 'qa', 'summarize', or 'extract'."


# Example usage
if __name__ == "__main__":
    # Load API key from environment
    load_dotenv()
    
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        print("❌ Error: OPENAI_API_KEY not found in .env file")
        exit(1)
    
    # Initialize agent
    agent = MarketAnalystAgent(api_key)
    
    # Load the market research document
    with open("report.txt", "r") as f:
        document_text = f.read()
    
    # Ingest document
    agent.ingest_document(document_text)
    
    print("\n" + "="*60)
    print("🤖 AI Market Analyst Ready!")
    print("="*60 + "\n")
    
    # Example queries demonstrating autonomous routing
    test_queries = [
        "What is Innovate Inc's market share?",
        "Summarize the competitive landscape",
        "Extract all competitors with their market shares as JSON"
    ]
    
    for query in test_queries:
        print(f"\n💬 Query: {query}")
        print("-" * 60)
        result = agent.process_query(query)
        print(f"📊 Result:\n{result}\n")