import os
import sys
import argparse
from backend.app.vector_store.faiss_store import FAISSIndexStore
from backend.app.rag.pipeline import RAGPipeline
from backend.app.core.config import settings
from backend.app.core.logger import logger
from dotenv import load_dotenv

# Load Environment Variables
load_dotenv()

def run_hybrid_query(user_query: str):
    """
    Executes a high-precision Hybrid Search query (BM25 + FAISS) 
    and generates an answer via Groq.
    """
    # 1. Initialize Vector Store
    store = FAISSIndexStore()
    
    # Check if index exists
    index_path = os.path.join(os.getcwd(), settings.FAISS_INDEX_PATH)
    if not os.path.exists(index_path):
        print(f"Error: Vector Index not found at {index_path}")
        print("Please run 'python scripts/build_vector_db.py' first.")
        sys.exit(1)

    try:
        print(f"[*] Loading Production Vector Store from: {settings.FAISS_INDEX_PATH}")
        store.load_index(settings.FAISS_INDEX_PATH)
        
        # 2. Initialize Pipeline (Contains Hybrid Retriever + Groq Generator)
        pipeline = RAGPipeline(store)
        
        print(f"[*] Executing Hybrid Search (BM25 Keyword + FAISS Dense Semantic)...")
        # We'll use the prepare_context to show what's being retrieved as requested by user
        context, citations = pipeline._prepare_context(user_query)
        
        if not context:
            print("[-] No relevant context found.")
            return

        print("\n========= RETRIEVED CONTEXT SOURCES =========")
        for citation in citations:
            print(f"- {citation['title']} (Source: {citation['source']})")

        # 3. Generate Answer
        print(f"\n[*] Sending context and query to Groq (Model: llama-3.3-70b-versatile)...")
        result = pipeline.answer_question(user_query)
        
        print("\n========= AI ANSWER =========")
        print(result["answer"])
        print("==================================================\n")

    except Exception as e:
        print(f"Fatal error during RAG query: {e}")
        logger.error(f"RAG Query Script Error: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Knowledge Assistant - Hybrid RAG Query CLI")
    parser.add_argument("query", type=str, nargs="?", help="The question to ask the research assistant.")
    
    args = parser.parse_args()
    
    # Default query if none provided
    query = args.query or "What are the core bottlenecks of Recurrent Neural Networks according to the Attention paper?"
    
    run_hybrid_query(query)
