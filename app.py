"""
Streamlit UI for AI Market Analyst
User-friendly interface for interacting with the agent
"""

import streamlit as st
import os
from dotenv import load_dotenv
from main import MarketAnalystAgent
import json

# Page configuration
st.set_page_config(
    page_title="AI Market Analyst",
    page_icon="📊",
    layout="wide"
)

# Load environment variables
load_dotenv()

# Initialize session state
if 'agent' not in st.session_state:
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        st.session_state.agent = MarketAnalystAgent(api_key)
        
        # Load document
        with open("report.txt", "r") as f:
            document_text = f.read()
        
        st.session_state.agent.ingest_document(document_text)
        st.session_state.document_loaded = True
    else:
        st.session_state.agent = None
        st.session_state.document_loaded = False

# Header
st.title("📊 AI Market Analyst")
st.markdown("### Intelligent Analysis of Innovate Inc. Market Research Report")

# Check if agent is initialized
if not st.session_state.agent:
    st.error("❌ OpenAI API key not found. Please set OPENAI_API_KEY in your .env file.")
    st.stop()

# Sidebar with information
with st.sidebar:
    st.header("📋 About")
    st.markdown("""
    This AI agent analyzes market research documents and provides:
    - **Q&A**: Answer specific questions
    - **Summarization**: Analyze market insights
    - **Data Extraction**: Extract structured data as JSON
    
    The agent automatically routes your query to the appropriate tool.
    """)
    
    st.header("📄 Document Status")
    if st.session_state.document_loaded:
        st.success("✅ Innovate Inc. Report Loaded")
        st.info(f"📦 Chunks: {len(st.session_state.agent.chunks)}")
    else:
        st.warning("⚠️ No document loaded")
    
    st.header("⚙️ Configuration")
    st.markdown("""
    **Chunking:**
    - Size: 700 characters
    - Overlap: 70 characters (10%)
    
    **Retrieval:**
    - k=3 (top 3 chunks)
    - Cosine similarity
    
    **Model:**
    - GPT-3.5-turbo
    - Temperature: 0
    """)
    
    st.header("🎯 Example Queries")
    st.markdown("""
    **Q&A Examples:**
    - What is Innovate Inc's market share?
    - Who are the main competitors?
    - What is the CAGR projection?
    - What is the projected market size by 2030?
    
    **Summarization Examples:**
    - Summarize the competitive landscape
    - What are the key findings?
    - Analyze the SWOT analysis
    - What are the main opportunities and threats?
    
    **Extraction Examples:**
    - Extract all competitors with market shares
    - List all strengths and weaknesses as JSON
    - Get all market size data as structured output
    - Extract SWOT elements
    """)

# Main interface
st.markdown("---")

# Mode selection
col1, col2 = st.columns([3, 1])

with col1:
    query = st.text_area(
        "💬 Enter your query:",
        height=100,
        placeholder="Ask a question, request a summary, or extract data..."
    )

with col2:
    st.markdown("#### Tool Selection")
    mode = st.radio(
        "Select mode:",
        ["🤖 Auto-Route", "❓ Q&A", "📝 Summarize", "📊 Extract"],
        help="Auto-Route lets the agent decide which tool to use"
    )

# Process button
if st.button("🚀 Process Query", type="primary", use_container_width=True):
    if not query.strip():
        st.warning("⚠️ Please enter a query.")
    else:
        with st.spinner("🤔 Processing your query..."):
            # Determine tool
            tool_map = {
                "🤖 Auto-Route": None,
                "❓ Q&A": "qa",
                "📝 Summarize": "summarize",
                "📊 Extract": "extract"
            }
            selected_tool = tool_map[mode]
            
            # Process query
            try:
                result = st.session_state.agent.process_query(query, selected_tool)
                
                # Display results
                st.markdown("---")
                st.success("✅ Query processed successfully!")
                
                # Show which tool was used (if auto-routed)
                if selected_tool is None:
                    detected_tool = st.session_state.agent.route_query(query)
                    tool_names = {
                        'qa': '❓ Q&A',
                        'summarize': '📝 Summarization',
                        'extract': '📊 Data Extraction'
                    }
                    st.info(f"🎯 Auto-routed to: **{tool_names.get(detected_tool, 'Unknown')}** tool")
                
                st.markdown("### 📊 Result:")
                
                # Format output based on type
                if isinstance(result, dict):
                    st.json(result)
                else:
                    st.markdown(result)
                
                # Add download option for JSON
                if isinstance(result, dict):
                    json_str = json.dumps(result, indent=2)
                    st.download_button(
                        label="📥 Download JSON",
                        data=json_str,
                        file_name="extracted_data.json",
                        mime="application/json"
                    )
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.exception(e)

# Quick action buttons
st.markdown("---")
st.markdown("#### 🎯 Quick Actions")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("💡 Example Q&A", use_container_width=True):
        st.session_state.example_query = "What is Innovate Inc's market share?"
        st.rerun()

with col2:
    if st.button("📋 Example Summary", use_container_width=True):
        st.session_state.example_query = "Summarize the competitive landscape"
        st.rerun()

with col3:
    if st.button("📊 Example Extract", use_container_width=True):
        st.session_state.example_query = "Extract all competitors with their market shares as JSON"
        st.rerun()

# Handle example queries
if 'example_query' in st.session_state:
    query = st.session_state.example_query
    del st.session_state.example_query
    st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p><strong>AI Market Analyst</strong> | Powered by OpenAI GPT-3.5 & Embeddings</p>
    <p>VAIA Agentic AI Residency Program Assignment</p>
    <p style='font-size: 0.8em;'>Built with: Python • OpenAI API • Streamlit • FastAPI</p>
</div>
""", unsafe_allow_html=True)