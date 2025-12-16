import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

@dataclass
class AzureOpenAISettings:
    api_key: str = os.getenv("AZURE_EMBEDDING_API_KEY", "")
    endpoint: str = os.getenv("AZURE_EMBEDDING_ENDPOINT", "")
    api_version: str = os.getenv("AZURE_OPENAI_API_VERSION", "2023-05-15")
    embedding_deployment: str = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
    llm_deployment: str = os.getenv("AZURE_LLM_DEPLOYMENT", "gpt-4o-mini")
    llm_api_key: str = os.getenv("AZURE_LLM_API_KEY", api_key) # Default to embedding key if not separate
    llm_endpoint: str = os.getenv("AZURE_LLM_ENDPOINT", endpoint) # Default to embedding endpoint
    llm_api_version: str = os.getenv("AZURE_LLM_API_VERSION", "2024-08-01-preview")

@dataclass
class QdrantSettings:
    url: str = os.getenv("QDRANT_URL", "")
    api_key: str = os.getenv("QDRANT_API_KEY", "")
    host: str = os.getenv("QDRANT_HOST", "localhost")
    port: int = int(os.getenv("QDRANT_PORT", 6333))
    path: str = os.getenv("QDRANT_PATH", "")
    collection_name: str = os.getenv("QDRANT_COLLECTION", "pdf_chunks")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", 1536))
    
    @property
    def is_local(self) -> bool:
        return not self.url and (bool(self.path) or self.host == "localhost")

@dataclass
class BedrockSettings:
    aws_access_key_id: str = os.getenv("AWS_ACCESS_KEY_ID", "")
    aws_secret_access_key: str = os.getenv("AWS_SECRET_ACCESS_KEY", "")
    region_name: str = os.getenv("AWS_REGION", "us-east-1")
    rerank_model_id: str = os.getenv("COHERE_RERANK_MODEL", "cohere.rerank-v3")

@dataclass
class AppSettings:
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_file: str = os.getenv("LOG_FILE", "documind.log")
    cache_dir: str = os.getenv("CACHE_DIR", "./cache")
    embedding_cache_dir: str = "./embedding_cache"
    
class Settings:
    azure: AzureOpenAISettings = AzureOpenAISettings()
    qdrant: QdrantSettings = QdrantSettings()
    bedrock: BedrockSettings = BedrockSettings()
    app: AppSettings = AppSettings()

settings = Settings()
