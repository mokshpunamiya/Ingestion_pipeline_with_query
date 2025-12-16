# nodes/rerank_node.py
# nodes/rerank_node.py

# nodes/rerank_node.py

# nodes/rerank_node.py
import os
import boto3
#from cohere.responses import CohereResponse  # Optional if you later use Cohere API directly
from typing import List
from langchain.schema import Document

# Load AWS credentials from environment or your settings
COHERE_AWS_ACCESS_KEY = os.getenv("COHERE_AWS_ACCESS_KEY")
COHERE_AWS_SECRET_KEY = os.getenv("COHERE_AWS_SECRET_KEY")
COHERE_BEDROCK_REGION = os.getenv("COHERE_BEDROCK_REGION", "us-east-1")  # default

# Initialize Bedrock client
bedrock_client = boto3.client(
    service_name="bedrock",
    region_name=COHERE_BEDROCK_REGION,
    aws_access_key_id=COHERE_AWS_ACCESS_KEY,
    aws_secret_access_key=COHERE_AWS_SECRET_KEY
)

def rerank_node(query: str, docs: List[Document], model: str = "cohere-rerank") -> List[Document]:
    """
    Rerank a list of documents using AWS Bedrock Cohere model.
    
    Args:
        query (str): The user query.
        docs (List[Document]): List of LangChain Document objects.
        model (str): Bedrock Cohere rerank model name.
    
    Returns:
        List[Document]: Documents sorted by relevance to query.
    """
    # Prepare input for Bedrock model
    input_text = {
        "input": query,
        "documents": [doc.page_content for doc in docs]
    }

    # Call the model
    response = bedrock_client.invoke_model(
        modelId=model,  # Bedrock model ID for Cohere reranking
        body=input_text
    )

    # Parse response (assuming Bedrock returns scores in JSON)
    try:
        result_json = response["body"].read().decode("utf-8")
        import json
        scores = json.loads(result_json)["scores"]  # adjust if response structure differs
    except Exception as e:
        print("Error parsing Bedrock response:", e)
        return docs

    # Attach scores to docs
    for doc, score in zip(docs, scores):
        doc.metadata["rerank_score"] = score

    # Sort documents by score descending
    sorted_docs = sorted(docs, key=lambda x: x.metadata.get("rerank_score", 0), reverse=True)
    return sorted_docs
