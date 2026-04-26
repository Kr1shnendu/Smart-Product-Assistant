import json
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("products.json") as f:
    products = json.load(f)

texts = []
metadata = []

for p in products:
    text = f"{p['name']} {p['category']} {p['description']} price {p['price']}"
    texts.append(text)
    metadata.append(p)

# Generate embeddings
embeddings = model.encode(texts)

# Create FAISS index
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings))

# Save index
faiss.write_index(index, "products.index")

# Save metadata
with open("metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)

print("Ingestion complete: FAISS index and metadata saved.")