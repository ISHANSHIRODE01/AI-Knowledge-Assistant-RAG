import re
import numpy as np
from typing import List, Dict, Any
from langchain_core.documents import Document

class CitationService:
    @staticmethod
    def extract_citations(retrieved_docs: List[Document], query: str, embedding_model: Any) -> List[Dict[str, Any]]:
        """
        Extract unique paper citations with an 'Evidence' snippet 
        based on sentence-level similarity to the user query.
        """
        unique_papers = {}
        query_embedding = np.array(embedding_model.embed_query(query))
        
        for doc in retrieved_docs:
            metadata = doc.metadata
            title = metadata.get("title", "Unknown Title")
            source = metadata.get("source", "Unknown Source")
            
            # Deduplicate by title
            if title in unique_papers:
                continue
                
            # Extract evidence snippet (most relevant sentence)
            content = doc.page_content.strip()
            # Split into sentences using high-level regex
            sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', content) if len(s.strip()) > 10]
            
            if not sentences:
                evidence = content[:150] + "..." if len(content) > 150 else content
            else:
                try:
                    # Embed all sentences
                    sentence_embeddings = np.array(embedding_model.embed_documents(sentences))
                    # Calculate cosine similarity (dot product of normalized vectors)
                    # For all-MiniLM-L6-v2, vectors are usually normalized or close to it
                    similarities = np.dot(sentence_embeddings, query_embedding)
                    best_idx = np.argmax(similarities)
                    evidence = sentences[best_idx]
                except Exception:
                    evidence = sentences[0] # Fallback
            
            unique_papers[title] = {
                "title": title,
                "source": source,
                "snippet": evidence  # This will be shown as 'Evidence' in frontend
            }
        
        return list(unique_papers.values())
