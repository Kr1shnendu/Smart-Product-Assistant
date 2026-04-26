from fastapi import FastAPI
import faiss
import pickle
import numpy as np
import os
from sentence_transformers import SentenceTransformer
import google.generativeai as genai


genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
llm = genai.GenerativeModel("gemini-2.5-flash-lite")


model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("products.index")

with open("metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

app = FastAPI()

def generate_answer(query, context):
    prompt = f"""
You are an AI shopping assistant.

Answer the user query using ONLY the provided context.
If the answer is not present, say: "Not enough information".

Give helpful recommendations, comparisons, and mention price if relevant.

Query:
{query}

Context:
{context}
"""
    response = llm.generate_content(prompt)
    return response.text


@app.get("/")
def home():
    return {"message": "RAG Product Assistant Started..."}

@app.get("/query")
def query(q: str):
    q_embedding = model.encode([q])

    D, I = index.search(np.array(q_embedding), k=3)

    results = [metadata[i] for i in I[0]]

    context = "\n".join([
        f"{r['name']} | ₹{r['price']} | {r['description']}"
        for r in results
    ])

    answer = generate_answer(q, context)

    return {
        "query": q,
        "results": results,
        "answer": answer
    }