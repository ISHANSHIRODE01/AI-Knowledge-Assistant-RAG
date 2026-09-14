from langchain_community.document_loaders import PyPDFLoader, ArxivLoader

class DocumentLoaderService:
    """
    Loads research papers from PDF files or directly from arXiv.
    """
    
    @staticmethod
    def load_pdf(file_path: str):
        loader = PyPDFLoader(file_path)
        return loader.load()

    @staticmethod
    def load_arxiv(query: str, max_docs: int = 5):
        loader = ArxivLoader(query=query, load_max_docs=max_docs)
        return loader.load()
