import json
import os
from typing import Any

BM25_B = 0.75
BM25_K1 = 1.5

RRF_K = 60
DEFAULT_ALPHA = 0.5

MAX_CHUNK_SIZE = 4
SCORE_PRECISION = 3
SEARCH_MULTIPLIER = 5
DEFAULT_CHUNK_SIZE = 200
DEFAULT_SEARCH_LIMIT = 5
DEFAULT_CHUNK_OVERLAP = 1
DOCUMENT_PREVIEW_LENGTH = 100
DEFAULT_SEMANTIC_CHUNK_SIZE = 4

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "movies.json")
GOLDEN_PATH = os.path.join(PROJECT_ROOT, "data", "golden_dataset.json")
STOPWORDS_PATH = os.path.join(PROJECT_ROOT, "data", "stopwords.txt")

CHUNK_METADATA_PATH = os.path.join(CACHE_DIR, "chunk_metadata.json")
MOVIE_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, "movie_embeddings.npy")
CHUNK_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, "chunk_embeddings.npy")


def load_movies() -> list[dict]:
    with open(DATA_PATH, "r") as f:
        data = json.load(f)
    return data["movies"]


def load_stopWords() -> set[str]:
    with open(STOPWORDS_PATH, "r") as f:
        return set(f.read().splitlines())


def load_golden_dataset() -> dict[str, Any]:
    with open(GOLDEN_PATH, "r") as f:
        return json.load(f)


def format_search_result(
    doc_id: str, title: str, document: str, score: float, **metadata: Any
) -> dict[str, Any]:
    """Create standardized search result

    Args:
        doc_id: Document ID
        title: Document title
        document: Display text (usually short description)
        score: Relevance/similarity score
        **metadata: Additional metadata to include

    Returns:
        Dictionary representation of search result
    """
    return {
        "id": doc_id,
        "title": title,
        "document": document,
        "score": round(score, SCORE_PRECISION),
        "metadata": metadata if metadata else {},
    }
