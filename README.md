# Chat with Docs (DocuMind)

DocuMind is an advanced document ingestion and RAG (Retrieval-Augmented Generation) pipeline designed to process documents, create embeddings using Azure OpenAI, and store them in Qdrant for efficient retrieval.

## Data Flow Architecture

The system follows a modular pipeline architecture:

1.  **File Discovery**: Recursively scans directories for supported file types (`.pdf`, `.docx`, `.txt`, etc.) and manages a file registry in SQLite to track changes and avoid re-processing.
2.  **Document Loader**: parses files into structured pages, extracting text, tables, and headers. Supports multiple formats including PDF (PyMuPDF), DOCX, PPTX, and images (OCR).
3.  **Text Cleaner**: Normalizes text, removes headers/footers, cleans up whitespace, and ensures UTF-8 encoding.
4.  **Chunking Layer**: Implements a hierarchical recursive chunking strategy with sliding windows to maintain context. Generates rich metadata for each chunk.
5.  **Embedding Generator**: Generates vector embeddings for chunks using Azure OpenAI's `text-embedding-3-small` model. Includes caching and cost monitoring.
6.  **Vector Storage**: Stores embeddings in Qdrant with payload metadata for hybrid search capabilities.

## Setup

### Prerequisites

*   Python 3.10+
*   Qdrant:
     *   **Option A (Recommended for local testing)**: Local Storage (configured via `QDRANT_PATH`).
     *   **Option B (Production)**: Qdrant Server instance (default: `localhost:6333`).
*   Azure OpenAI API access

### Installation

1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Configure `.env`:
    ```ini
    EMBEDDING_BINDING="azure_openai"
    EMBEDDING_DIM="1536"
    EMBEDDING_MODEL="text-embedding-3-small"
    AZURE_EMBEDDING_API_KEY="your_api_key"
    AZURE_EMBEDDING_ENDPOINT="your_endpoint"
    AZURE_EMBEDDING_DEPLOYMENT="text-embedding-3-small"
    AZURE_OPENAI_API_VERSION="2023-05-15"
    
    # Qdrant Configuration (Local Mode)
    QDRANT_PATH=./qdrant_db
    
    # OR for Qdrant Server
    # QDRANT_HOST=localhost
    # QDRANT_PORT=6333
    ```

## Usage

### Running Ingestion

To ingest documents from a specific directory:

```bash
python main.py "path/to/documents"
```

This command will:
*   Scan the directory for supported files.
*   Check if files have been modified since the last run.
*   Process new or updated files through the pipeline.
*   Store results in Qdrant.

### Viewing Statistics

To view ingestion statistics (total files, chunks, success rate):

```bash
python main.py --stats
```

## Modules

*   `main.py`: CLI entry point.
*   `ingestion_pipeline.py`: Orchestrates the flow between all layers.
*   `file_discovery.py`: Manages file scanning and registry (SQLite).
*   `document_loader.py`: Handles various file format parsing.
*   `text_cleaner.py`: Sanitizes and normalizes text.
*   `chunking_layer.py`: Splits text into semantic chunks.
*   `embedding_generator.py`: Interfaces with Azure OpenAI.
*   `vector_storage.py`: MANAGES Qdrant interactions.
*   `ingestion_audit.py`: Logs processing metrics to SQLite.

## Troubleshooting

*   **Qdrant Connection Error**: Ensure Qdrant is running (`docker run -p 6333:6333 qdrant/qdrant`).
*   **Azure OpenAI Error**: Verify API key, endpoint, and deployment name in `.env`.
