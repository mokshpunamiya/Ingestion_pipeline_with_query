import cohere
# from config.settings import COHERE_API_KEY, COHERE_RERANK_MODEL


def get_reranker():
    client = cohere.Client(COHERE_API_KEY)
    model = COHERE_RERANK_MODEL
    return client, model
