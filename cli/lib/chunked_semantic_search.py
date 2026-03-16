import os
import json

import numpy as np

from .semantic_search import SemanticSearch, semantic_chunking, cosine_similarity

from .search_utils import (
    CHUNK_METADATA_PATH,
    DEFAULT_CHUNK_OVERLAP,
    CHUNK_EMBEDDINGS_PATH,
    DOCUMENT_PREVIEW_LENGTH,
    DEFAULT_SEMANTIC_CHUNK_SIZE,
    load_movies,
    format_search_result,
)

class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None


    def build_chunk_embeddings(self, documents) -> np.ndarray:
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}

        all_chunks = []
        chunk_metadata = []

        for idx, doc in enumerate(documents):
            text = doc.get("description", "")
            if not text.strip():
                continue

            chunks = semantic_chunking(
                text,
                max_chunk_size=DEFAULT_SEMANTIC_CHUNK_SIZE,
                overlap=DEFAULT_CHUNK_OVERLAP,
            )

            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                chunk_metadata.append(
                    {"movie_idx": idx, "chunk_idx": i, "total_chunks": len(chunks)}
                )
        
        self.chunk_metadata = chunk_metadata
        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)

        os.makedirs(os.path.dirname(CHUNK_EMBEDDINGS_PATH), exist_ok=True)
        np.save(CHUNK_EMBEDDINGS_PATH, self.chunk_embeddings)

        with open(CHUNK_METADATA_PATH, "w") as f:
            json.dump(
                {"chunks": chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2
            )

        return self.chunk_embeddings
    
    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}

        if os.path.exists(CHUNK_EMBEDDINGS_PATH) and os.path.exists(CHUNK_METADATA_PATH):
            self.chunk_embeddings = np.load(CHUNK_EMBEDDINGS_PATH)

            with open(CHUNK_METADATA_PATH, "r") as f:
                metadata = json.load(f)
                self.chunk_metadata = metadata["chunks"]
            return self.chunk_embeddings

        return self.build_chunk_embeddings(documents)
    

    def search_chunks(self, query: str, limit: int = 10) -> list[dict]:
        if self.chunk_embeddings is None or self.chunk_embeddings is None:
            raise ValueError("No chunk embeddings loaded. Call `load_or_create_chunk_embeddings` first.")

        query_embedding = self.generate_embedding(query)

        similarities = []
        for i, chunk_embedding in enumerate(self.chunk_embeddings):
            similarity = cosine_similarity(query_embedding, chunk_embedding)

            similarities.append(
                (similarity,
                {
                    "chunk_idx": i,
                    "movie_idx": self.chunk_metadata[i]["movie_idx"],
                    "score": similarity
                }))
            
        movie_scores = {}
        for similarity, metadata in similarities:
            movie_idx = metadata["movie_idx"]
            if movie_idx not in movie_scores or similarity > movie_scores[movie_idx]:
                movie_scores[movie_idx] = similarity
        
        sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for movie_idx, score in sorted_movies[:limit]:
            if movie_idx is None:
                continue

            doc = self.documents[movie_idx]
            results.append(
                format_search_result(
                    doc_id=doc["id"],
                    title=doc["title"],
                    document=doc["description"][:DOCUMENT_PREVIEW_LENGTH],
                    score=score,
                )
            )

        return results
    

def embed_chunks() -> np.ndarray:
    movies = load_movies()
    search = ChunkedSemanticSearch()
    return search.load_or_create_chunk_embeddings(movies)


def search_chunked(query: str, limit: int = 10):
    movies = load_movies()
    search = ChunkedSemanticSearch()
    search.load_or_create_chunk_embeddings(movies)
    results = search.search_chunks(query, limit)    
    return {"query": query, "results": results}