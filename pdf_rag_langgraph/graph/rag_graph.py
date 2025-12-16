from nodes.retrieve_node import retrieve_node
from nodes.rerank_node import rerank_node
from nodes.generate_node import generate_node

def build_rag_graph():
    class RAGGraph:
        def invoke(self, inputs):
            query = inputs["query"]

            # Step 1: Semantic search with cosine similarity
            docs = retrieve_node(query)

            # Step 2: Rerank top documents with Cohere
            top_docs = rerank_node(query, docs)

            # Step 3: Generate answer with GPT-4.1-mini
            answer = generate_node(query, top_docs)

            return {"answer": answer}
    return RAGGraph()
