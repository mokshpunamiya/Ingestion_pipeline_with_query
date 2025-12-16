from ingestion.pdf_ingest import ingest_pdf
from graph.rag_graph import build_rag_graph

PDF_PATH = r"D:\Accely--Eerly\EerlyStudio\pdf_rag_langgraph\sap_compliance.pdf"  # <-- path to your PDF

# ingest PDF once
ingest_pdf(PDF_PATH)

# build RAG graph
graph = build_rag_graph()

while True:
    query = input("\nAsk a question (or 'exit'): ")
    if query.lower() == "exit":
        break

    result = graph.invoke({"query": query})
    print("\nAnswer:\n", result["answer"])
