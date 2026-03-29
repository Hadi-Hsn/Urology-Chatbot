"""RAG module: loads Q&A.json, embeds with OpenAI, searches with FAISS."""

import json
import hashlib
import os
import pickle

import faiss
import numpy as np
from openai import OpenAI

from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSIONS,
    QA_JSON_PATH,
    RAG_TOP_K,
    RAG_SCORE_THRESHOLD,
)

CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache")
INDEX_PATH = os.path.join(CACHE_DIR, "faiss.index")
META_PATH = os.path.join(CACHE_DIR, "meta.pkl")
HASH_PATH = os.path.join(CACHE_DIR, "qa_hash.txt")


def _file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _load_qa() -> list[dict]:
    with open(QA_JSON_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    # Filter out entries with empty questions
    return [entry for entry in raw if entry.get("question", "").strip()]


def _get_embeddings(texts: list[str], client: OpenAI) -> np.ndarray:
    """Embed a list of texts in batches."""
    all_embeddings = []
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        batch_embs = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embs)
    return np.array(all_embeddings, dtype="float32")


def _build_index(qa_data: list[dict], client: OpenAI):
    """Build FAISS index from Q&A data and cache it."""
    texts = []
    for entry in qa_data:
        procedure = entry.get("procedure", "")
        category = entry.get("category", "")
        prefix = ""
        if procedure:
            prefix += f"Procedure: {procedure}\n"
        if category:
            prefix += f"Category: {category}\n"
        texts.append(f"{prefix}Question: {entry['question']}\nAnswer: {entry['answer']}")
    embeddings = _get_embeddings(texts, client)

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(EMBEDDING_DIMENSIONS)
    index.add(embeddings)

    os.makedirs(CACHE_DIR, exist_ok=True)
    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(qa_data, f)
    with open(HASH_PATH, "w") as f:
        f.write(_file_hash(QA_JSON_PATH))

    return index, qa_data


def load_knowledge_base() -> tuple:
    """Load or build the FAISS index. Returns (index, qa_data, client)."""
    client = OpenAI(api_key=OPENAI_API_KEY)
    qa_data = _load_qa()
    current_hash = _file_hash(QA_JSON_PATH)

    # Check if cached index is still valid
    if (
        os.path.exists(INDEX_PATH)
        and os.path.exists(META_PATH)
        and os.path.exists(HASH_PATH)
    ):
        with open(HASH_PATH) as f:
            cached_hash = f.read().strip()
        if cached_hash == current_hash:
            index = faiss.read_index(INDEX_PATH)
            with open(META_PATH, "rb") as f:
                qa_data = pickle.load(f)
            return index, qa_data, client

    index, qa_data = _build_index(qa_data, client)
    return index, qa_data, client


def search_knowledge_base(
    query: str,
    index: faiss.Index,
    qa_data: list[dict],
    client: OpenAI,
    top_k: int = RAG_TOP_K,
) -> list[dict]:
    """Search the knowledge base for relevant Q&A pairs."""
    query_emb = _get_embeddings([query], client)
    faiss.normalize_L2(query_emb)
    scores, indices = index.search(query_emb, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or score < RAG_SCORE_THRESHOLD:
            continue
        entry = qa_data[idx]
        result = {
            "question": entry["question"],
            "answer": entry["answer"],
            "relevance_score": float(score),
        }
        if entry.get("procedure"):
            result["procedure"] = entry["procedure"]
        if entry.get("category"):
            result["category"] = entry["category"]
        results.append(result)
    return results
