from langchain.chat_models import AzureChatOpenAI
from src.config.settings import settings


def get_llm():
    return AzureChatOpenAI(
        deployment_name=settings.azure.llm_deployment,
        openai_api_key=settings.azure.llm_api_key,
        openai_api_base=settings.azure.llm_endpoint,
        openai_api_version=settings.azure.llm_api_version,
        temperature=0,
    )
