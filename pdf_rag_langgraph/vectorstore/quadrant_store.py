from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams
from langchain_qdrant import QdrantVectorStore
from src.config.settings import settings
from embeddings.azure_embeddings import get_embeddings

def get_qdrant_client():
    client = QdrantClient(
        url=settings.qdrant.url,
        api_key=settings.qdrant.api_key,
    )

    # Auto-create collection if it doesn't exist
    try:
        client.get_collection(settings.qdrant.collection_name)
    except Exception:
        client.recreate_collection(
            collection_name=settings.qdrant.collection_name,
            vectors_config=VectorParams(
                size=settings.qdrant.embedding_dim,
                distance="Cosine"
            )
        )
    return client


def get_vectorstore():
    embeddings = get_embeddings()
    client = get_qdrant_client()
    return QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant.collection_name,
        embedding=embeddings,
    )
