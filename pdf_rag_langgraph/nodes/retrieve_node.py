from vectorstore.quadrant_store import get_vectorstore
from embeddings.azure_embeddings import get_embeddings
import numpy as np

vectorstore = get_vectorstore()
embeddings = get_embeddings()

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def retrieve_node(query: str, top_k: int = 10):
    # Embed the query
    query_vec = embeddings.embed_query(query)

    # Fetch all candidate documents from vectorstore (or top 50 approximate nearest)
    docs = vectorstore.similarity_search(query, k=50)  

    # Compute cosine similarity with query
    scores = []
    for doc in docs:
        doc_vec = embeddings.embed_query(doc.page_content)  # or precomputed if stored
        scores.append(cosine_similarity(query_vec, doc_vec))

    # Sort by similarity
    sorted_docs = [doc for _, doc in sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)]

    # Return top_k documents
    return sorted_docs[:top_k]
