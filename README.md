# 📊 AI Market Analyst Agent

An intelligent AI agent that performs comprehensive analysis of market research documents with three core capabilities: Q&A, Summarization, and Structured Data Extraction. Built for the VAIA Agentic AI Residency Program.

## 🎯 Features

- **General Q&A**: Answer specific questions about market research documents using RAG
- **Market Research Summarization**: Provide comprehensive analysis and insights
- **Structured Data Extraction**: Extract specific data points in JSON format
- **Autonomous Routing**: Automatically selects the appropriate tool based on query intent
- **REST API**: FastAPI backend with interactive documentation
- **Web UI**: User-friendly Streamlit interface
- **Dockerized**: Fully containerized for easy deployment

## 🏗️ Architecture
```
Document → Chunking → Embeddings → Retrieval (Cosine Similarity)
                                         ↓
User Query → Router → Tool Selection → LLM + RAG → Response
              (Auto)   (Q&A/Summarize/Extract)
```

## 📋 Prerequisites

- Python 3.12+
- OpenAI API key
- 2GB+ RAM

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/prashantnthakkar/ai-market-analyst.git
cd ai-market-analyst
```

### 2. Create Virtual Environment
```bash
python3 -m venv venv

# Mac/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables

Create a `.env` file in the project root:
```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 5. Run the Application

**Option A: Streamlit UI (Recommended)**
```bash
streamlit run app.py
```
Visit: http://localhost:8501

**Option B: FastAPI Backend**
```bash
python api.py
```
Visit: http://localhost:8000/docs for interactive API documentation

**Option C: Command Line**
```bash
python main.py
```

## 🐳 Docker Deployment

### Build Image
```bash
docker build -t ai-market-analyst .
```

### Run Container (Streamlit)
```bash
docker run -p 8501:8501 --env-file .env ai-market-analyst
```

### Run Container (FastAPI)
```bash
docker run -p 8000:8000 --env-file .env ai-market-analyst python api.py
```

## 📡 API Usage

### Endpoint Overview

- `POST /query` - Process query with auto-routing
- `POST /qa` - Q&A endpoint
- `POST /summarize` - Summarization endpoint
- `POST /extract` - Data extraction endpoint
- `GET /health` - Health check

### Example 1: Auto-Routing
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is Innovate Inc'\''s market share?"
  }'
```

**Response:**
```json
{
  "query": "What is Innovate Inc's market share?",
  "result": "12%",
  "status": "success"
}
```

### Example 2: Q&A Tool
```bash
curl -X POST "http://localhost:8000/qa" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Who are the main competitors?"
  }'
```

**Response:**
```json
{
  "question": "Who are the main competitors?",
  "answer": "The main competitors are Synergy Systems with 18% market share, FutureFlow with 15% market share, and QuantumLeap with 3% market share.",
  "tool": "qa",
  "status": "success"
}
```

### Example 3: Summarization Tool
```bash
curl -X POST "http://localhost:8000/summarize" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Summarize the SWOT analysis"
  }'
```

**Response:**
```json
{
  "query": "Summarize the SWOT analysis",
  "summary": "Innovate Inc. demonstrates strong technical capabilities with robust architecture and customer loyalty. However, challenges include slower feature development and premium pricing. Key opportunities lie in expanding to healthcare and finance sectors, while threats include aggressive competitor pricing and rapid innovation from emerging players.",
  "tool": "summarize",
  "status": "success"
}
```

### Example 4: Data Extraction Tool
```bash
curl -X POST "http://localhost:8000/extract" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Extract all competitors with their market shares"
  }'
```

**Response:**
```json
{
  "query": "Extract all competitors with their market shares",
  "extracted_data": {
    "competitors": [
      {
        "name": "Innovate Inc.",
        "market_share": "12%"
      },
      {
        "name": "Synergy Systems",
        "market_share": "18%"
      },
      {
        "name": "FutureFlow",
        "market_share": "15%"
      },
      {
        "name": "QuantumLeap",
        "market_share": "3%"
      }
    ]
  },
  "tool": "extract",
  "status": "success"
}
```

## 🎨 Design Decisions

### 1. Chunking Strategy

**Choice:** Fixed-size chunking with overlap

**Parameters:**
- **Chunk Size:** 700 characters
- **Overlap:** 70 characters (10%)

**Justification:**

1. **Why 700 characters?**
   - Approximately 175 words or 2-3 sentences
   - Large enough to capture complete concepts and context
   - Small enough for focused, relevant retrieval
   - Balances token usage with retrieval quality
   - **Tested alternatives:** 400 chars (too fragmented), 1000 chars (too much noise)

2. **Why 10% overlap?**
   - Industry standard for text chunking
   - Prevents information loss at chunk boundaries
   - 70 characters (~17 words) captures sentence-level context
   - Ensures queries matching boundary content retrieve complete information

3. **Alternative Considered:**
   - Paragraph-based splitting (natural boundaries)
   - **Rejected:** Inconsistent chunk sizes, no overlap protection
   - Fixed chunking provides predictable, reliable retrieval quality

**Result:** Creates ~3-4 consistent chunks from the market research document with seamless context preservation.

---

### 2. Embedding Model

**Choice:** OpenAI `text-embedding-3-small`

**Justification:**
- **Cost-Effective**: $0.02 per 1M tokens (5x cheaper than text-embedding-3-large)
- **Performance**: Excellent retrieval quality (62.3% on MTEB benchmark)
- **Dimension**: 1536 dimensions provide rich semantic representation
- **Speed**: Fast embedding generation for real-time applications
- **Integration**: Seamless integration with OpenAI ecosystem

**Comparison with Alternatives:**
- **vs. text-embedding-3-large**: Similar performance at 5x lower cost
- **vs. Sentence Transformers (local)**: OpenAI offers better convenience, no GPU required
- **vs. Cohere embeddings**: Better integration with GPT models

**Trade-offs Acknowledged:**

**Why OpenAI for this assignment:**
- Fictional, non-sensitive demo data
- Negligible cost (~$0.001 total for entire project)
- Superior quality (1536 dims, 62.3% MTEB benchmark)
- Fast development (2-day deadline constraint)
- Ecosystem consistency (already using GPT-3.5)

**Production Considerations:**

For real-world deployment, embedding choice depends on:
- **Sensitive data?** → Use local Sentence Transformers (all-MiniLM-L6-v2)
- **High volume?** → Consider costs, possibly migrate to local models
- **Offline required?** → Must use local embeddings
- **Public data + budget?** → OpenAI is excellent choice

**Alternative Available:** The embedding logic is abstracted - swapping to `sentence-transformers` requires changing only 5 lines of code.

---

### 3. Vector Database / Retrieval Method

**Choice:** In-memory NumPy arrays with cosine similarity

**Justification:**
- **Simplicity**: No external dependencies or services
- **Performance**: Fast for small document sets (<1000 chunks)
- **Transparency**: Direct control over retrieval logic
- **Zero Configuration**: No database setup or management
- **Development Speed**: Immediate functionality without infrastructure

**Implementation Details:**
- Uses `sklearn.metrics.pairwise.cosine_similarity`
- Retrieves top k=3 most similar chunks
- Cosine similarity measures semantic closeness (0-1 scale)

**Alternative Considerations:**
- **Chroma/Pinecone**: Overkill for single document, adds complexity
- **FAISS**: Requires additional setup, less transparent
- **For production at scale**: Would migrate to Pinecone or Weaviate

**When to use Vector DB:**
- Multiple documents (>100)
- Frequent updates
- Distributed systems
- Advanced filtering needs

---

### 4. Data Extraction Prompt Design

**Strategy for Reliable JSON Output:**

**Prompt Elements:**
1. **Explicit Format Request**: "Return ONLY a valid JSON object"
2. **No Extra Text**: "Do not include any text before or after the JSON"
3. **Clear Structure**: "Use clear key names and organize logically"
4. **Context Provision**: Include relevant document chunks

**Parsing Robustness:**
```python
# Clean markdown code blocks
if text.startswith("```json"):
    text = text[7:]
# Trim whitespace
text = text.strip()
# Parse with error handling
try:
    data = json.loads(text)
except:
    return {"error": "...", "raw": text}
```

**Why This Works:**
- Clear instructions reduce ambiguity
- Markdown cleaning handles LLM formatting habits
- Error handling provides fallback response
- Temperature=0 ensures consistency

---

### 5. LLM Selection

**Choice:** GPT-3.5-turbo with temperature=0

**Justification:**
- **Cost-Effective**: 60% cheaper than GPT-4
- **Fast Response**: Lower latency improves UX
- **Sufficient Capability**: Excellent for structured RAG tasks
- **Consistency**: Temperature=0 ensures deterministic outputs

**Temperature=0 Benefits:**
- Same query → same answer (reproducible)
- Factual, precise responses
- No creative variation needed for business data

---

### 6. Retrieval Parameters

**k=3 (Number of chunks retrieved)**

**Justification:**
- Provides sufficient context without overwhelming the LLM
- For 3-4 chunk document, retrieves majority of relevant content
- Tested alternatives: k=1 (insufficient), k=5 (too much noise)
- Balances token usage with answer quality

**Cosine Similarity Threshold:**
- No minimum threshold (retrieves top k regardless)
- Suitable for small, focused documents
- For production: Add similarity threshold (e.g., >0.5)

---

## 📊 Project Structure
```
ai-market-analyst/
├── main.py              # Core agent logic with RAG implementation
├── api.py               # FastAPI application
├── app.py               # Streamlit UI
├── report.txt           # Market research document
├── requirements.txt     # Python dependencies
├── Dockerfile          # Container configuration
├── .env                # Environment variables (not in repo)
├── .env.example        # Environment template
├── .gitignore          # Git ignore rules
└── README.md           # This file
```

## 🧪 Testing the Agent

### Quick Test Queries
```python
# Run main.py to test all three tools
python main.py

# Test queries included:
# 1. Q&A: "What is Innovate Inc's market share?"
# 2. Summarize: "Summarize the competitive landscape"
# 3. Extract: "Extract all competitors with their market shares as JSON"
```

### Interactive Testing
```bash
# Open Streamlit UI
streamlit run app.py

# Try these example queries:
1. "What is the projected market size by 2030?"
2. "Analyze Innovate Inc's strengths and weaknesses"
3. "Extract all SWOT elements as structured data"
```

## 📈 Performance Considerations

- **Embedding Time**: ~0.5s for document ingestion (3-4 chunks)
- **Query Processing**: ~2-3s per query (embedding + retrieval + LLM)
- **Memory Usage**: ~200MB base + embeddings in memory
- **API Rate Limits**: Respects OpenAI's rate limits

## 🔒 Security Notes

- Never commit `.env` file with API keys
- Use environment variables for sensitive data
- Implement rate limiting for production use
- Add authentication for public deployments

## 🐛 Troubleshooting

### Issue: "OPENAI_API_KEY not found"
**Solution:** Create `.env` file with your API key

### Issue: "Module not found"
**Solution:** Ensure virtual environment is activated and run `pip install -r requirements.txt`

### Issue: Port already in use
**Solution:** 
```bash
# Mac/Linux - Kill process on port
lsof -ti:8501 | xargs kill -9  # Streamlit
lsof -ti:8000 | xargs kill -9  # FastAPI
```

## 🎁 Bonus Features Implemented

### ✅ Bonus 1: Autonomous Routing

The agent automatically determines which tool to use based on query intent:
```python
def route_query(self, query: str) -> str:
    """Routes query to appropriate tool: qa, summarize, or extract"""
```

**Routing Logic:**
- **Q&A**: Detects question words (who, what, when, where, why, how)
- **Summarize**: Identifies summary/analysis requests
- **Extract**: Recognizes data extraction and JSON requests

### ✅ Bonus 3: Dockerization

Full Docker support with:
- Lightweight Python 3.12 slim base image
- Multi-process support (API and UI)
- Environment variable handling

### ✅ Bonus 4: Web UI

Streamlit interface featuring:
- Auto-routing mode with visual indicator
- Manual tool selection
- Example queries in sidebar
- JSON visualization and download
- Real-time processing feedback

## 📝 Future Enhancements

- [ ] Multi-document support
- [ ] Conversation history
- [ ] Advanced analytics dashboard
- [ ] Export functionality (PDF reports)
- [ ] Batch processing API
- [ ] Vector database integration (Pinecone/Weaviate)

## 👤 Author

Created for VAIA Agentic AI Residency Program

**Submission Date:** November 2025

## 📄 License

MIT License - Free to use for learning and development

## 🙏 Acknowledgments

- OpenAI for GPT-3.5 and embeddings API
- Streamlit for rapid UI development
- FastAPI for modern API framework
- scikit-learn for cosine similarity implementation

---

**Note**: This project demonstrates a production-ready RAG implementation without LangChain dependencies, using direct OpenAI API integration for maximum control and transparency.