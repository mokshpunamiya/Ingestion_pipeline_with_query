from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams
from langchain_qdrant import QdrantVectorStore
from config.settings import (
    QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION, EMBEDDING_DIM
)
from embeddings.azure_embeddings import get_embeddings

def get_qdrant_client():
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
    )

    # Auto-create collection if it doesn't exist
    try:
        client.get_collection(QDRANT_COLLECTION)
    except Exception:
        client.recreate_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=EMBEDDING_DIM,  # <-- use embedding dim from settings
                distance="Cosine"
            )
        )
    return client


def get_vectorstore():
    embeddings = get_embeddings()
    client = get_qdrant_client()
    return QdrantVectorStore(
        client=client,
        collection_name=QDRANT_COLLECTION,
        embedding=embeddings,
    )
