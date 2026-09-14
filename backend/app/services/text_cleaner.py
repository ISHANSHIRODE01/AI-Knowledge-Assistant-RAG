import re
from typing import List

class TextCleaner:
    """Utility class for cleaning and deduplicating text responses."""
    
    @staticmethod
    def remove_repeated_phrases(text: str) -> str:
        """Remove repeated phrases and words from text using aggressive regex."""
        if not text:
            return ""

        # 1. Fix word-level doubling (e.g., "MachineMachine" or "that that")
        # Handle "WordWord" (no space)
        text = re.sub(r'(\b\w+)\1', r'\1', text)
        
        # Handle "word word" (with space)
        text = re.sub(r'\b(\w+)(?:\s+\1\b)+', r'\1', text, flags=re.IGNORECASE)

        # 2. Fix multi-word phrase level doubling (e.g., "This is a test This is a test")
        # Optimization: We look for long repeated blocks (5+ chars)
        # We do this multiple times to catch nested repeats
        for _ in range(3):
            # This handles phrases like "Learning (ML) is a subfield Learning (ML) is a subfield"
            text = re.sub(r'(.{8,})\1', r'\1', text, flags=re.DOTALL)
            
        # 3. Final cleanup of punctuation and whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\s+\.', '.', text)
        
        return text.strip()
    
    @staticmethod
    def deduplicate_sources(citations: List[dict]) -> List[dict]:
        """Remove duplicate sources using paper title as unique key."""
        seen_titles = set()
        unique_citations = []
        
        for citation in citations:
            title = citation.get('title', '').strip()
            if title and title not in seen_titles:
                seen_titles.add(title)
                unique_citations.append(citation)
        
        return unique_citations
