import os

import chromadb

CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")

client = chromadb.HttpClient(host=CHROMA_HOST, port=8000)
collection = client.get_collection("surrounded_by_idiots")

while True:
    question = input("\nAsk a question (or type 'quit'): ").strip()
    if question.lower() == "quit":
        break
    if not question:
        continue

    results = collection.query(query_texts=[question], n_results=3)

    for doc, distance in zip(results["documents"][0], results["distances"][0]):
        print(f"\n----- distance: {distance:.3f} -----")
        print(doc)