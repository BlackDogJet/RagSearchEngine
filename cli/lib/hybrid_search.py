import os

from typing import Optional

from .search_utils import (
    RRF_K,
    DEFAULT_ALPHA,
    SEARCH_MULTIPLIER,
    DEFAULT_SEARCH_LIMIT,
    load_movies,
)

from .keyword_search import InvertedIndex
from .query_enhancement import enhance_query
from .reranking import rerank_query
from .chunked_semantic_search import ChunkedSemanticSearch


class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()


    def _bm25_search(self, query, limit) -> list[dict]:
        self.idx.load()
        return self.idx.bm25_search(query, limit)


    def weighted_search(self, query, alpha, limit=5) -> list[dict]:
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        normalized_bm25_scores = normalize_scores([result["score"] for result in bm25_results])
        normalized_semantic_scores = normalize_scores([result["score"] for result in semantic_results])

        combined_results = {}

        for i, bm25_result in enumerate(bm25_results):
            normalized_scores = normalized_bm25_scores[i]

            combined_results[bm25_result["id"]] = {
                "id": bm25_result["id"],
                "title": bm25_result["title"],
                "description": bm25_result["document"],
                "bm25_score": normalized_scores,
                "semantic_score": 0.0,
            }

        for i, result in enumerate(semantic_results):
            normalized_scores = normalized_semantic_scores[i]

            if result["id"] in combined_results:
                if normalized_scores > combined_results[result["id"]]["semantic_score"]:
                    combined_results[result["id"]]["semantic_score"] = normalized_scores
            else:
                combined_results[result["id"]] = {
                    "id": result["id"],
                    "title": result["title"],
                    "description": result["description"],
                    "bm25_score": 0.0,
                    "semantic_score": normalized_scores,
                }

        for result in combined_results.values():
            result["hybrid_score"] = hybrid_score(result["bm25_score"], result["semantic_score"], alpha)

        sorted_results = sorted(combined_results.values(), key=lambda x: x["hybrid_score"], reverse=True)
        return sorted_results[:limit]


    def rrf_search(self, query, k, limit=10):
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        combined_results = {}

        for i, bm25_result in enumerate(bm25_results):
            combined_results[bm25_result["id"]] = {
                "id": bm25_result["id"],
                "title": bm25_result["title"],
                "description": bm25_result["document"],
                "bm25_rank": i + 1,
                "semantic_rank": float("inf"),
            }

        for i, result in enumerate(semantic_results):
            if result["id"] in combined_results:
                combined_results[result["id"]]["semantic_rank"] = i + 1
            else:
                combined_results[result["id"]] = {
                    "id": result["id"],
                    "title": result["title"],
                    "description": result["document"],
                    "bm25_rank": float("inf"),
                    "semantic_rank": i + 1,
                }

        for result in combined_results.values():
            bm25_score = 1 / (k + result["bm25_rank"])
            semantic_score = 1 / (k + result["semantic_rank"])
            result["rrf_score"] = bm25_score + semantic_score

        sorted_results = sorted(combined_results.values(), key=lambda x: x["rrf_score"], reverse=True)
        return sorted_results[:limit]


def normalize_scores(scores) -> list[float]:
    if not scores:
        return []

    max_score = max(scores)
    min_score = min(scores)

    if max_score == min_score:
        return [1.0 for _ in scores]

    return [(score - min_score) / (max_score - min_score) for score in scores]


def hybrid_score(bm25_score, semantic_score, alpha=0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score


def hybrid_search(query, alpha=DEFAULT_ALPHA, limit=DEFAULT_SEARCH_LIMIT) -> list[dict]:
    movies = load_movies()
    search = HybridSearch(movies)
    return search.weighted_search(query, alpha, limit)


def rrf_search(
        query: str,
        k: int=RRF_K,
        enhance: Optional[str]=None,
        rerank_method: Optional[str]=None,
        limit: int=DEFAULT_SEARCH_LIMIT
    ) -> list[dict]:
    movies = load_movies()
    search = HybridSearch(movies)
    
    original_query = query
    enhanced_query = None
    if enhance:
        enhanced_query = enhance_query(query, method=enhance)
        query = enhanced_query

    search_limit = limit
    if rerank_method:
        search_limit = limit * SEARCH_MULTIPLIER

    results = search.rrf_search(query, k, search_limit)

    reranked = False
    if rerank_method:
        reranked = True
        results = rerank_query(results, query, method=rerank_method, limit=limit)

    return {
        "original_query": original_query,
        "enhanced_query": enhanced_query,
        "enhance_method": enhance,
        "rerank_method": rerank_method,
        "reranked": reranked,
        "query": query,
        "k": k,
        "results": results,
    }
