from langchain_huggingface import HuggingFaceEmbeddings
from backend.app.core.config import settings

def get_embedding_model(model_provider: str = "huggingface"):
    """
    Returns the selected embedding model.
    """
    model_name = settings.EMBEDDING_MODEL_NAME
    
    # BGE models require a prefix for better retrieval
    model_kwargs = {'device': 'cpu', 'local_files_only': settings.EMBEDDINGS_LOCAL_ONLY}
    encode_kwargs = {'normalize_embeddings': True} # set True to compute cosine similarity
    
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
