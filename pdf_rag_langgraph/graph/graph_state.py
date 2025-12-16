from typing import TypedDict, List
from langchain.schema import Document

class GraphState(TypedDict):
    query: str
    retrieved_docs: List[Document]
    reranked_docs: List[Document]
    answer: str
