from llms.azure_llm import get_llm

llm = get_llm()

def generate_node(query, docs):
    context = "\n\n".join([doc.page_content for doc in docs])
    prompt = f"Answer the question based on the following context:\n{context}\n\nQuestion: {query}"
    response = llm.generate([{"role": "user", "content": prompt}])
    return response.generations[0][0].text
