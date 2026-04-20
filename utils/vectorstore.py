import numpy as np
import openai

try:
    from openai.error import OpenAIError
except ImportError:
    OpenAIError = Exception


def create_embeddings(texts: list[str], model: str = "text-embedding-3-large") -> list[list[float]]:
    if not texts:
        return []

    try:
        response = openai.Embedding.create(model=model, input=texts)
        embeddings = [item["embedding"] for item in response["data"]]
        return embeddings
    except OpenAIError as exc:
        raise RuntimeError(f"OpenAI embedding request failed: {exc}")
    except Exception as exc:
        raise RuntimeError(f"Embedding creation failed: {exc}")


def build_vector_index(embeddings: list[list[float]]):
    if not embeddings:
        raise ValueError("No embeddings provided to build vector index.")

    return np.array(embeddings, dtype="float32")


def search_index(index: np.ndarray, query_embedding: list[float], top_k: int = 5) -> list[dict[str, float]]:
    if index is None or len(index) == 0:
        return []

    query_vector = np.array(query_embedding, dtype="float32")
    if query_vector.ndim != 1:
        query_vector = query_vector.flatten()

    query_norm = np.linalg.norm(query_vector)
    if query_norm == 0:
        return []

    query_vector = query_vector / query_norm
    index_norm = np.linalg.norm(index, axis=1, keepdims=True)
    index_norm[index_norm == 0] = 1.0
    normalized_index = index / index_norm

    similarities = normalized_index.dot(query_vector)
    top_indices = np.argsort(-similarities)[:top_k]
    return [
        {"index": int(idx), "score": float(similarities[idx])}
        for idx in top_indices
    ]
