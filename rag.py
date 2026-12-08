"""Local RAG pipeline for TicketPilot policy documents using fastembed."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

POLICIES_DIR = Path("policies")
CACHE_PATH = Path("embeddings.json")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
MIN_SCORE = 0.68

_embedder = None
_index_cache = None
_last_cache_stats = {"cached": 0, "newly_embedded": 0, "total_chunks": 0}


def _get_embedder() -> TextEmbedding:
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(EMBEDDING_MODEL)
    return _embedder


def chunk_text(
    text: str, source: str, min_words: int = 200, max_words: int = 400
) -> list[dict]:
    """Split text into paragraph-aware chunks of roughly 200-400 words."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current_parts = []
    current_words = 0

    for para in paragraphs:
        para_words = len(para.split())
        if current_parts and current_words + para_words > max_words and current_words >= min_words:
            chunks.append(
                {
                    "source": source,
                    "chunk_id": f"chunk{len(chunks)}",
                    "text": "\n\n".join(current_parts),
                }
            )
            current_parts = [para]
            current_words = para_words
        else:
            current_parts.append(para)
            current_words += para_words

    if current_parts:
        chunks.append(
            {
                "source": source,
                "chunk_id": f"chunk{len(chunks)}",
                "text": "\n\n".join(current_parts),
            }
        )
    return chunks


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_policy_index() -> list[dict]:
    """Load policy docs, chunk them, and resolve embeddings via SHA-256 cache."""
    global _index_cache, _last_cache_stats
    if _index_cache is not None:
        return _index_cache

    cache = {}
    if CACHE_PATH.exists():
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            cache = json.load(f)

    all_chunks = []
    for path in sorted(POLICIES_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_text(text, source=path.name))

    missing_texts = []
    missing_hashes = []
    cached_count = 0

    for chunk in all_chunks:
        h = _hash_text(chunk["text"])
        chunk["hash"] = h
        if h in cache:
            chunk["embedding"] = cache[h]
            cached_count += 1
        else:
            missing_texts.append(chunk["text"])
            missing_hashes.append(h)

    newly_embedded = len(missing_texts)
    if missing_texts:
        embedder = _get_embedder()
        vectors = [vec.tolist() for vec in embedder.embed(missing_texts)]
        for h, vec in zip(missing_hashes, vectors):
            cache[h] = vec
        for chunk in all_chunks:
            if "embedding" not in chunk:
                chunk["embedding"] = cache[chunk["hash"]]
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f)

    _last_cache_stats = {
        "cached": cached_count,
        "newly_embedded": newly_embedded,
        "total_chunks": len(all_chunks),
    }
    print(
        f"[RAG Cache] Loaded {cached_count} chunks from cache, "
        f"newly embedded {newly_embedded} chunks (total {len(all_chunks)})."
    )
    _index_cache = all_chunks
    return _index_cache


def get_cache_stats() -> dict:
    if _index_cache is None:
        load_policy_index()
    return dict(_last_cache_stats)


def search_policy_docs(query: str, top_k: int = 3) -> dict:
    """Search policy chunks by cosine similarity and apply minimum score threshold."""
    chunks = load_policy_index()
    if not chunks:
        return {"results": [], "note": "no relevant policy found"}

    embedder = _get_embedder()
    q_vec = np.array(list(embedder.embed([query]))[0], dtype=np.float32)
    q_norm = np.linalg.norm(q_vec) or 1.0

    scored = []
    for chunk in chunks:
        c_vec = np.array(chunk["embedding"], dtype=np.float32)
        c_norm = np.linalg.norm(c_vec) or 1.0
        score = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))
        scored.append(
            {
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "score": round(score, 4),
                "text": chunk["text"],
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    filtered = [item for item in scored[:top_k] if item["score"] >= MIN_SCORE]
    if not filtered:
        return {"results": [], "note": "no relevant policy found"}
    return {"results": filtered}


if __name__ == "__main__":
    load_policy_index()
    for q in [
        "refund window 30 days",
        "shipping delay carrier trace",
        "do you offer gift cards or price matching",
    ]:
        print(f"\nQuery: {q}")
        res = search_policy_docs(q, top_k=3)
        print("Note:", res.get("note", "ok"))
        for r in res["results"]:
            print(f"  {r['source']}#{r['chunk_id']} (score={r['score']})")
