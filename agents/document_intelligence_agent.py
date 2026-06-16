import os
import faiss
import pickle
import numpy as np

from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline
from rank_bm25 import BM25Okapi

SENSOR_KNOWLEDGE = {
    "sensor_2": "Fan inlet flow",
    "sensor_3": "Low pressure compressor temperature",
    "sensor_4": "Compressor pressure",
    "sensor_7": "Core engine temperature",
    "sensor_8": "Bypass airflow",
    "sensor_11": "Air flow efficiency",
    "sensor_12": "High pressure compressor efficiency",
    "sensor_13": "Compressor discharge temperature",
    "sensor_15": "Rotor vibration",
    "sensor_17": "Turbine temperature",
    "sensor_20": "Pressure ratio",
    "sensor_21": "Fuel flow rate"
}

ROOT_CAUSE_MAP = {
    "sensor_2": "Air intake inefficiency",
    "sensor_3": "Low pressure compressor degradation",
    "sensor_4": "Pressure instability",
    "sensor_7": "Thermal stress",
    "sensor_8": "Airflow imbalance",
    "sensor_11": "Efficiency loss",
    "sensor_12": "Compressor degradation",
    "sensor_13": "Overheating in compressor stage",
    "sensor_15": "Bearing wear",
    "sensor_17": "Turbine overheating",
    "sensor_20": "Seal leakage",
    "sensor_21": "Fuel imbalance"
}

# -----------------------------
# Load Models & Data
# -----------------------------

# Load FAISS index
index = faiss.read_index("../vector_store/maintenance_index.faiss")

# Load chunks
with open("../vector_store/chunks.pkl", "rb") as f:
    all_chunks = pickle.load(f)

# Embedding model
embedding_model = SentenceTransformer(
    "BAAI/bge-large-en-v1.5"
)

# Cross-encoder reranker
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# -----------------------------
# BM25 Setup
# -----------------------------

tokenized_corpus = [
    chunk["content"].lower().split()
    for chunk in all_chunks
]

bm25 = BM25Okapi(tokenized_corpus)

# -----------------------------
# Intent Classifier
# -----------------------------

def classify_intent(query):
    q = query.lower()

    if "how" in q:
        return "procedure"
    elif "what to do" in q or "fix" in q or "action" in q:
        return "action"
    elif "why" in q or "cause" in q:
        return "cause"
    elif "symptom" in q:
        return "symptom"
    else:
        return "unknown"

# -----------------------------
# BM25 Search
# -----------------------------

def bm25_search(query, top_k=5):
    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)
    indices = np.argsort(scores)[::-1][:top_k]
    return [all_chunks[i] for i in indices]

# -----------------------------
# Vector Search (FAISS)
# -----------------------------

def vector_search(query, top_k=10):

    query_embedding = embedding_model.encode([query])

    distances, indices = index.search(
        query_embedding.astype("float32"),
        top_k
    )

    results = []

    for distance, idx in zip(distances[0], indices[0]):
        if distance > 0.6:      # tune later
            results.append(all_chunks[idx])

    return results

# Hybrid Retrieval
# -----------------------------

def hybrid_retrieval(query):

    bm25_docs = bm25_search(query, top_k=5)
    vector_docs = vector_search(query, top_k=10)

    combined = []
    seen = set()

    for doc in bm25_docs + vector_docs:
        text = doc["content"]

        if text not in seen:
            combined.append(doc)
            seen.add(text)

    return combined

# -----------------------------
# Reranking
# -----------------------------

def rerank(query, docs, top_k=3):
 
    pairs = [(query, d["content"]) for d in docs]
 
    scores = reranker.predict(pairs)
 
    max_score = max(scores)
 
 
    # Reject irrelevant queries
    if max_score < 0:
        return []
 
    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )
 
    return [doc for doc, _ in ranked[:top_k]]

# -----------------------------
# Final Retrieval Pipeline
# -----------------------------

def retrieve_documents(query):

    candidates = hybrid_retrieval(query)

    top_docs = rerank(query, candidates, top_k=3)

    return top_docs

# -----------------------------
# Document Intelligence Agent
# -----------------------------

def build_query(top_sensors):

    causes = [
        ROOT_CAUSE_MAP[s]
        for s in top_sensors
        if s in ROOT_CAUSE_MAP
    ]

    if len(causes) > 0:
        query = "engine maintenance fault repair " + " ".join(causes)
    else:
        query = "engine compressor failure repair maintenance procedure"

    return query


def document_agent(input_data):
    # ✅ Case 1 — Hybrid (BEST)
    if isinstance(input_data, dict):
        query = input_data.get("query", "")
        fault = input_data.get("fault", "")

        # ✅ combine user intent + actual observed issue
        query = f"{fault} maintenance procedure {query}".strip()


    # ✅ Case 2 — Voice-only
    elif isinstance(input_data, str):
        query = input_data
    # ✅ Fallback
    else:
        query = "engine maintenance troubleshooting"

    intent = classify_intent(query)
    docs = retrieve_documents(query)

    if len(docs) == 0:
        return {
            "query": query,
            "intent": "unknown",
            "message": "No relevant maintenance information found",
            "sources": []
        }

    context = "\n\n".join([d["content"] for d in docs])

    prompt = f"""
You are a maintenance expert.

Use only the given context.

If the information is not relevant, say:
"No relevant information found."

Context:
{context}

Question:
{query}

Answer:
"""

    context = "\n\n".join(
    [d["content"] for d in docs]
    )
 

    return {
        "query": query,
        "intent": intent,
        "context": context,
        "sources": [d["source"] for d in docs]
    }
 
