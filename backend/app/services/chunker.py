from langchain_text_splitters import RecursiveCharacterTextSplitter

class ChunkerService:
    """
    Research papers must be chunked because LLMs cannot process full papers.
    Default chunk size is 500 with an overlap of 100.
    """
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    def chunk_documents(self, documents):
        """
        Splits loaded documents into smaller chunks.
        """
        return self.text_splitter.split_documents(documents)
