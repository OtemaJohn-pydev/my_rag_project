import json
import os
from pathlib import Path

import chromadb

CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")

chunks = json.loads(Path("app/chunks.json").read_text(encoding="utf-8"))

client = chromadb.HttpClient(host=CHROMA_HOST, port=8000)
collection = client.get_or_create_collection("surrounded_by_idiots")

for start in range(0, len(chunks), 100):
    batch = chunks[start:start + 100]
    ids = [f"chunk_{i}" for i in range(start, start + len(batch))]
    collection.upsert(ids=ids, documents=batch)
    print(f"Loaded {start + len(batch)} of {len(chunks)}")

print(f"Stored {collection.count()} chunks")