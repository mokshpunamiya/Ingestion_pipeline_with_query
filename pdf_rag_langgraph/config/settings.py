import os

# -----------------------------
# AZURE EMBEDDINGS
# -----------------------------
AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
AZURE_EMBEDDING_MODEL = os.getenv("AZURE_EMBEDDING_MODEL", "text-embedding-3-large")
AZURE_EMBEDDING_API_KEY = os.getenv("AZURE_EMBEDDING_API_KEY")
AZURE_EMBEDDING_ENDPOINT = os.getenv("AZURE_EMBEDDING_ENDPOINT", "https://knowledge-orchestration.openai.azure.com/")
EMBEDDING_DIM = os.getenv("EMBEDDING_DIM", "1536")

# -----------------------------
# AZURE LLM
# -----------------------------
AZURE_LLM_DEPLOYMENT = os.getenv("AZURE_LLM_DEPLOYMENT", "gpt-4.1-mini")
AZURE_LLM_API_KEY = os.getenv("AZURE_LLM_API_KEY")
AZURE_LLM_ENDPOINT = os.getenv("AZURE_LLM_ENDPOINT", "https://knowledge-orchestration.openai.azure.com/")
AZURE_API_VERSION = os.getenv("AZURE_API_VERSION", "2025-01-01-preview")

# -----------------------------
# QDRANT
# -----------------------------
QDRANT_URL = os.getenv("QDRANT_URL", "https://b1319def-618c-4f26-8676-003eda4bb787.us-east-1-1.aws.cloud.qdrant.io:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "pdf_chunks")

# -----------------------------
# COHERE RERANK
# -----------------------------
# AWS Bedrock settings
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
COHERE_RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "cohere-rerank-3")
