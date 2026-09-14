# System Architecture: AI Knowledge Assistant

## 1. System Architecture Explanation

The **AI Knowledge Assistant** is a production-grade Retrieval-Augmented Generation (RAG) system specifically designed for processing, querying, and synthesizing information from thousands of research papers.

At its core, the system abstracts the complexity of processing large PDFs and arXiv papers into a streamlined pipeline:

1. **Ingestion & Processing:** Papers are fetched (via `ArxivLoader`) or uploaded (`PyPDFLoader`), then passed through a text chunker to divide them into semantically meaningful pieces (e.g., 500 characters with 100 character overlap). This is to adhere to the context window limits of LLMs.
2. **Embedding & Indexing:** Each chunk is converted into a dense vector embedding using `sentence-transformers/all-MiniLM-L6-v2` (for local cost-efficiency) or OpenAI's `text-embedding-3-large`. These vectors are then indexed into a local `FAISS` database for lightning-fast similarity searches. Metadata (like paper title, authors, and arXiv ID) is stored alongside the document chunks or tracked in a PostgreSQL database for relational queries.
3. **Retrieval & Generation:** When a user queries the system via the React frontend, the FastAPI backend embeds the query, retrieves the top-K most relevant chunks from FAISS, and constructs a prompt (using our predefined `QA_PROMPT_TEMPLATE`). The LLM (OpenAI or Llama) then generates a concise, accurate answer, extracting citations directly from the retrieved metadata.
4. **Conversational Memory:** The system utilizes LangChain's conversational memory components, optionally backed by Redis, to retain context for follow-up questions.

## 2. Architecture Diagram

```mermaid
graph TD
    %% Frontend
    subgraph Frontend [React Chat UI]
        UI[User Interface]
        Chat[Chat Session]
    end

    %% Backend API
    subgraph Backend [FastAPI Backend]
        API[API Router]
        Pipeline[RAG Pipeline]
        Gen[Generator / LLM]
        Mem[Conversational Memory]
        Redis[(Redis Cache - Optional)]
    end

    %% Ingestion System
    subgraph Ingestion [Document Ingestion Pipeline]
        Docs[Raw PDFs / arXiv API]
        Loader[Document Loader]
        Chunker[Text Splitter]
        Embed[Embedding Model]
    end

    %% Storage
    subgraph Data Layer
        FAISS[(FAISS Vector DB)]
        PG[(PostgreSQL - Metadata)]
    end

    %% Flows
    UI -->|Query + History| API
    API -->|Route| Pipeline
    Pipeline -->|Embed Query| Embed
    Embed -->|Vector| FAISS
    FAISS -->|Top-K Chunks + Metadata| Pipeline
    Pipeline -->|Context + Query| Gen
    Mem <-->|State| Pipeline
    Mem <--> Redis
    Gen -->|Response + Citations| API
    API -->|JSON| UI

    %% Ingestion Flow
    Docs --> Loader
    Loader --> Chunker
    Chunker --> Embed
    Embed --> FAISS
    Loader -->|Paper Metadata| PG
```

## 3. GitHub Project Structure

```text
AI-Knowledge-Assistant-RAG/
│
├── backend/
│   ├── app/
│   │   ├── api/                # FastAPI routes (query.py, ingest.py, health.py)
│   │   ├── core/               # App config, constants (Prompts), loggers
│   │   ├── rag/                # RAG components (generator, embeddings, pipeline, retriever)
│   │   ├── vector_store/       # FAISS indexing and retrieval wrappers
│   │   ├── services/           # Document loading, chunking, citation formatting
│   │   └── main.py             # FastAPI application entry point
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/                   # React + Tailwind + Chat UI
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/           # API integration
│   │   └── App.jsx
│   └── package.json
│
├── data/                       # Local raw data storage (e.g., downloaded PDFs)
├── notebooks/                  # RAG experimentation and evaluations
├── scripts/                    # Utilities for bulk arXiv downloads & index building
├── tests/                      # Pytest suite for the RAG pipeline
├── docker-compose.yml          # Container orchestration (FastAPI, React, Redis, Postgres)
└── README.md
```

## 4. Backend Module Design

* **`api/`**: Exposes RESTful endpoints. `ingest.py` handles asynchronous document processing tasks. `query.py` handles user questions, maintaining chat history.
* **`services/document_loader.py`**: Interacts with `ArxivLoader` and `PyPDFLoader` to extract raw text and metadata.
* **`services/chunker.py`**: Utilizes `RecursiveCharacterTextSplitter` configured for optimal LLM context windows (e.g., 500/100).
* **`rag/embeddings.py`**: A factory pattern returning either HuggingFace embeddings (`all-MiniLM-L6-v2`) or OpenAI embeddings based on environment configuration.
* **`vector_store/faiss_store.py`**: Wraps the FAISS `IndexFlatL2`, managing index saving/loading to disk, and abstracting the similarity search parameters (k, score thresholds).
* **`rag/pipeline.py` & `rag/generator.py`**: The orchestration layer. It receives a query, fetches memory, embeds the query, retrieves from the vector store, formats the context into the `QA_PROMPT_TEMPLATE`, calls the LLM, and formats the response with extracted metadata citations.

## 5. API Specification

### 1. `POST /api/v1/query`

* **Description**: Submits a user question to the RAG pipeline.
* **Request Body**:

  ```json
  {
    "session_id": "uuid-1234",
    "question": "What is the attention mechanism?",
    "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
  }
  ```

* **Response Body**:

  ```json
  {
    "answer": "The attention mechanism allows models to focus on specific parts of the input sequence...",
    "citations": [
      {"title": "Attention Is All You Need", "source": "arXiv:1706.03762", "page": 4}
    ]
  }
  ```

### 2. `POST /api/v1/ingest/arxiv`

* **Description**: Triggers a background job to download and index a specific arXiv paper.
* **Request Body**:

  ```json
  { "arxiv_id": "1706.03762" }
  ```

### 3. `GET /api/v1/health`

* **Description**: Checks the health of the API, Vector DB, and LLM connection.

## 6. Data Ingestion Pipeline

1. **Trigger**: An admin runs `python scripts/build_vector_db.py` or uses the `/ingest` API.
2. **Download**: `ArxivLoader` fetches the paper's metadata and text content.
3. **Database (SQL)**: A record is created in PostgreSQL with `id`, `title`, `authors`, `abstract`, and `publish_date`.
4. **Chunking**: The text is passed to `ChunkerService` and split into chunks of 500 characters.
5. **Metadata Tagging**: Each chunk is tagged with the PostgreSQL `id` and source.
6. **Embedding Generation**: The chunks are sent in batches to the embedding model (e.g., Sentence Transformers).
7. **Vector Indexing**: The resulting vectors and their metadata payloads are added to the `FAISSIndexStore`.
8. **Persistence**: The FAISS index is saved to the local disk (`data/faiss_index/`).

## 7. Example User Query Flow

1. **User asks:** "How does the transformer model scale compared to RNNs?"
2. **Frontend** sends the query and the current chat history to `/api/v1/query`.
3. **Stand-alone Question Formulation**: The backend (if chat history exists) uses an LLM to rewrite the query into a standalone question reflecting the history.
4. **Retrieval**: The standalone question is embedded. FAISS performs a similarity search, returning the top 5 chunks containing texts about Transformer scalability and RNN bottlenecks.
5. **Prompt Construction**: The backend applies the chunks to the strict `QA_PROMPT_TEMPLATE` along with the question.
6. **Generation**: The LLM generates the answer, strictly adhering to the context, and cites the sources provided in the metadata of the retrieved chunks.
7. **Response Logging**: The interaction is saved to Redis/Conversational Memory.
8. **Formatting**: The backend parses out the citations and sends the structured JSON back to the frontend.
9. **UI Display**: The React frontend displays the "MessageBubble" and renders beautiful "CitationCards" below the response.

## 8. Scaling Strategy

As the collection grows beyond a few thousand papers:

1. **Vector DB Migration**: Migrate from the in-memory/local FAISS to a distributed, purpose-built Vector Database like **Qdrant**, **Pinecone**, or **Milvus** which handles sharding and scaling inherently.
2. **Hybrid Search**: Combine Dense Vector Search (Embeddings) with Sparse Keyword Search (e.g., BM25 via ElasticSearch) to improve retrieval accuracy for highly specific scientific terminologies.
3. **Asynchronous Ingestion**: Utilize **Celery** or **Kafka** to handle document ingestion queues, ensuring the API doesn't block while processing massive PDFs.
4. **Advanced RAG Strategies**: Implement Parent-Child Document Retrievers (embed small chunks for accurate retrieval, but pass the larger parent chunk to the LLM for context) to improve generated answer quality.
