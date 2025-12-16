from langchain_openai import AzureOpenAIEmbeddings
from config.settings import (
    AZURE_EMBEDDING_DEPLOYMENT,
    AZURE_EMBEDDING_API_KEY,
    AZURE_EMBEDDING_ENDPOINT,
)


def get_embeddings():
    return AzureOpenAIEmbeddings(
        azure_deployment=AZURE_EMBEDDING_DEPLOYMENT,
        api_key=AZURE_EMBEDDING_API_KEY,
        azure_endpoint=AZURE_EMBEDDING_ENDPOINT,
    )
