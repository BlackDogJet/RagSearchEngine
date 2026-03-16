
import os
import re
import numpy as np

from sentence_transformers import SentenceTransformer

from .search_utils import CACHE_DIR, load_movies

MOVIE_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, "movie_embeddings.npy")


class SemanticSearch:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.embeddings = None
        self.documents = None
        self.document_map = {}


    def generate_embedding(self, text) -> list[float]:
        if not text:
            return []
        
        return self.model.encode([text])[0]
    
    
    def build_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
        movies = []

        for doc in documents:
            self.document_map[doc["id"]] = doc
            movies.append(f"{doc['title']}: {doc['description']}")

        self.embeddings = self.model.encode(movies, show_progress_bar=True)

        os.makedirs(os.path.dirname(MOVIE_EMBEDDINGS_PATH), exist_ok=True)
        np.save(MOVIE_EMBEDDINGS_PATH, self.embeddings)
        return self.embeddings
    

    def load_or_create_embeddings(self, documents) -> np.ndarray:
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}

        if os.path.exists(MOVIE_EMBEDDINGS_PATH):
            self.embeddings = np.load(MOVIE_EMBEDDINGS_PATH)

            if len(self.embeddings) == len(documents):
                return self.embeddings

        return self.build_embeddings(documents)
    

    def search(self, query, limit) -> list[dict]:
        if self.embeddings is None or self.embeddings.size == 0:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")

        if self.documents is None or len(self.documents) == 0:
            raise ValueError("No documents loaded. Call `load_or_create_embeddings` first.")

        query_embedding = self.generate_embedding(query)

        similarities = []
        for i, doc_embedding in enumerate(self.embeddings):
            similarity = cosine_similarity(query_embedding, doc_embedding)
            similarities.append((similarity, self.documents[i]))

        similarities.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, doc in similarities[:limit]:
            results.append(
                {
                    "score": score,
                    "title": doc["title"],
                    "description": doc["description"],
                }
            )

        return results

def verify_model():
    semanticSearch = SemanticSearch()

    print(f"Model loaded: {semanticSearch.model}")
    print(f"Max sequence length: {semanticSearch.model.max_seq_length}")


def verify_embedding():
    semanticSearch = SemanticSearch()
    movies = load_movies()
    embeddings = semanticSearch.load_or_create_embeddings(movies)
    print(f"Number of docs:   {len(movies)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")


def embed_text(text):
    semanticSearch = SemanticSearch()
    embedding = semanticSearch.generate_embedding(text)

    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {len(embedding)}")


def embed_query_text(query):
    semanticSearch = SemanticSearch()
    embedding = semanticSearch.generate_embedding(query)

    print(f"Query: {query}")
    print(f"First 5 dimensions: {embedding[:5]}")
    print(f"Shape: {embedding.shape}")


def search(query, limit):
    semanticSearch = SemanticSearch()
    movies = load_movies()
    semanticSearch.load_or_create_embeddings(movies)
    results = semanticSearch.search(query, limit)

    for i, result in enumerate(results, 1):
        print(f"{i}. {result['title']} (score: {result['score']})")
        print(result['description'])
        print()


def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


def fixed_size_chunking(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0.")
    if overlap < 0:
        raise ValueError("Overlap must be non-negative.")
    if overlap >= chunk_size:
        raise ValueError("Overlap must be less than chunk size.")

    text = text.split()
    chunk_size = chunk_size
    overlap =  overlap
    
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i : i + chunk_size]

        if chunks and len(chunk) <= overlap:
            break

        chunks.append(" ".join(chunk))

    return chunks


def chunk_text(text: str, chunk_size: int, overlap: int) -> None:
    chunks = fixed_size_chunking(text, chunk_size, overlap)
    
    print(f"Chunking {len(text)} characters")
    for i, chunk in enumerate(chunks):
        print(f"{i + 1}. {chunk}")


def semantic_chunking(text: str, max_chunk_size: int, overlap: int) -> list[str]:
    if max_chunk_size <= 0:
        raise ValueError("Max chunk size must be greater than 0.")
    if overlap < 0:
        raise ValueError("Overlap must be non-negative.")
    if overlap >= max_chunk_size:
        raise ValueError("Overlap must be less than max chunk size.")

    text = text.strip()
    if not text:
        return []
    
    sentences = re.split(r"(?<=[.!?])\s+", text)

    if len(sentences) == 1 and not text.endswith((".", "!", "?")):
        sentences = [text]

    sentences = [s.strip() for s in sentences if s.strip()]

    chunk = ""
    chunks = []

    step = max_chunk_size - overlap

    for i in range(0, len(sentences), step):
        chunk = sentences[i: i + max_chunk_size]
        if not chunk:
            continue

        if chunks and len(chunk) <= overlap:
            break

        chunks.append(" ".join(chunk))
    
    return chunks

def semantic_chunk_text(text: str, max_chunk_size: int, overlap: int) -> None:
    chunks = semantic_chunking(text, max_chunk_size, overlap)
    
    print(f"Semantically chunking {len(text)} characters")
    for i, chunk in enumerate(chunks):
        print(f"{i + 1}. {chunk}")