from langchain_openai import AzureOpenAIEmbeddings
from src.config.settings import settings


def get_embeddings():
    return AzureOpenAIEmbeddings(
        azure_deployment=settings.azure.embedding_deployment,
        api_key=settings.azure.api_key,
        azure_endpoint=settings.azure.endpoint,
    )
