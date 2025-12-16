from langchain.chat_models import AzureChatOpenAI
from config.settings import AZURE_LLM_DEPLOYMENT, AZURE_LLM_API_KEY, AZURE_LLM_ENDPOINT, AZURE_API_VERSION


def get_llm():
    return AzureChatOpenAI(
        deployment_name=AZURE_LLM_DEPLOYMENT,
        openai_api_key=AZURE_LLM_API_KEY,
        openai_api_base=AZURE_LLM_ENDPOINT,
        openai_api_version=AZURE_API_VERSION,
        temperature=0,
    )
