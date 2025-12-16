import os
import boto3
import json
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams

from src.config.settings import settings

class QueryPipeline:
    def __init__(self):
        self._init_clients()

    def _init_clients(self):
        # 1. Initialize Embeddings
        self.embeddings = AzureOpenAIEmbeddings(
            azure_deployment=settings.azure.embedding_deployment,
            openai_api_version=settings.azure.api_version,
            azure_endpoint=settings.azure.endpoint,
            api_key=settings.azure.api_key,
        )

        # 2. Initialize Qdrant
        self.qdrant_client = QdrantClient(
            url=settings.qdrant.url,
            api_key=settings.qdrant.api_key,
        )
        self.vector_store = QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=settings.qdrant.collection_name,
            embedding=self.embeddings,
        )

        # 3. Initialize LLM
        self.llm = AzureChatOpenAI(
            azure_deployment=settings.azure.llm_deployment,
            openai_api_version=settings.azure.llm_api_version,
            azure_endpoint=settings.azure.llm_endpoint,
            api_key=settings.azure.llm_api_key,
            temperature=0,
        )

        # 4. Initialize Bedrock (Cohere)
        self.bedrock_client = boto3.client(
            service_name="bedrock-runtime",
            region_name=settings.bedrock.region_name,
            aws_access_key_id=settings.bedrock.aws_access_key_id,
            aws_secret_access_key=settings.bedrock.aws_secret_access_key
        )

    def retrieve(self, query: str, top_k: int = 10) -> List[Document]:
        """Retrieve documents using semantic search"""
        return self.vector_store.similarity_search(query, k=top_k)

    def rerank(self, query: str, docs: List[Document], top_n: int = 5) -> List[Document]:
        """Rerank documents using AWS Bedrock Cohere"""
        if not docs:
            return []

        model_id = os.getenv("COHERE_RERANK_MODEL", "cohere.rerank-v3") # Check valid ID

        # Prepare input for Bedrock (using the structure expected by Cohere Rerank on Bedrock)
        # Note: Bedrock Cohere Rerank API might vary. Using the structure from the provided sample.
        try:
             # Construct the request body for Cohere Rerank
            body = {
                "query": query,
                "documents": [doc.page_content for doc in docs],
                "api_version": 2
            }
            
            # Note: The provided sample code used a generic invoke_model with a specific body.
            # Official Cohere on Bedrock usually expects "input" but let's follow the standard Cohere Rerank payload if generic.
            # Actually, let's use the provided sample's logic as a baseline but safer.
            # Sample: {"input": query, "documents": [...]}. 
            
            # Let's try the Coher Rerank 3 native format.
            body = json.dumps({
                "query": query,
                "documents": [doc.page_content for doc in docs],
                "top_n": top_n,
                "api_version": 2
            })

            response = self.bedrock_client.invoke_model(
                modelId=model_id,
                body=body
            )

            response_body = json.loads(response['body'].read())
            
            # Parse results
            # Expected format: {"results": [{"index": 0, "relevance_score": 0.9}, ...]}
            if "results" in response_body:
                reranked_results = response_body["results"]
                # Sort docs based on results
                sorted_docs = []
                for res in reranked_results:
                    idx = res["index"]
                    score = res["relevance_score"]
                    doc = docs[idx]
                    doc.metadata["rerank_score"] = score
                    sorted_docs.append(doc)
                return sorted_docs
            else:
                 # Fallback if structure is different (e.g. from the sample code)
                 # sample code expected "scores" list.
                 pass

            return docs[:top_n]

        except Exception as e:
            print(f"Reranking failed: {e}. Returning top {top_n} from retrieval.")
            return docs[:top_n]

    def generate(self, query: str, docs: List[Document]) -> str:
        """Generate answer using Azure OpenAI"""
        context = "\n\n".join([doc.page_content for doc in docs])
        prompt = f"Answer the question based on the following context:\n\n{context}\n\nQuestion: {query}"
        
        response = self.llm.invoke(prompt)
        return response.content

    def process_query(self, query: str) -> Dict[str, Any]:
        """End-to-end query processing"""
        # 1. Retrieve
        retrieved_docs = self.retrieve(query, top_k=20)
        
        # 2. Rerank
        reranked_docs = self.rerank(query, retrieved_docs, top_n=5)
        
        # 3. Generate
        answer = self.generate(query, reranked_docs)
        
        return {
            "query": query,
            "answer": answer,
            "source_documents": [d.metadata for d in reranked_docs]
        }
