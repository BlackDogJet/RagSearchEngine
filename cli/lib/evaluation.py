import os
import json

from .search_utils import (
    RRF_K,
    DEFAULT_SEARCH_LIMIT,
    load_movies,
    load_golden_dataset,
)

from dotenv import load_dotenv
from google import genai

from .hybrid_search import HybridSearch
from .semantic_search import SemanticSearch


load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable not set")

client = genai.Client(api_key=api_key)
model = "gemini-2.5-flash"


def precision_at_k(retrieved_docs: list[str], relevant_docs: set[str], k: int = RRF_K) -> float:
    relevant_count = 0    
    for doc in retrieved_docs[:k]:
        if doc in relevant_docs:
            relevant_count += 1
    
    return relevant_count / k


def recall_at_k(
    retrieved_docs: list[str], relevant_docs: set[str], k: int = 5
) -> float:
    top_k = retrieved_docs[:k]
    relevant_count = 0
    for doc in top_k:
        if doc in relevant_docs:
            relevant_count += 1
    return relevant_count / len(relevant_docs)


def f1_score(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0
    return 2 * (precision * recall) / (precision + recall)


def evaluate_search(limit: int = DEFAULT_SEARCH_LIMIT) -> dict:
    movies = load_movies()
    golden_data = load_golden_dataset()
    test_cases = golden_data["test_cases"]

    semantic_search = SemanticSearch()
    semantic_search.load_or_create_embeddings(movies)
    hybrid_search = HybridSearch(movies)

    total_precision = 0
    results_by_query = {}
    for test_case in test_cases:
        query = test_case["query"]
        relevant_docs = set(test_case["relevant_docs"])
    
        search_results = hybrid_search.rrf_search(query, k=RRF_K, limit=limit)

        retrieved_docs = []
        for result in search_results:
            title = result.get("title", "")
            
            if title:
                retrieved_docs.append(title)

        recall = recall_at_k(retrieved_docs, relevant_docs, limit)
        precision = precision_at_k(retrieved_docs, relevant_docs, limit)
        f1 = f1_score(precision, recall)

        results_by_query[query] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "retrieved": retrieved_docs[:limit],
            "relevant": list(relevant_docs),
        }

        total_precision += precision

    return {
        "test_cases_count": len(test_cases),
        "limit": limit,
        "results": results_by_query,
    }


def judge_results(query: str, search_results: list[dict]) -> list[int]:
    if not api_key:
        print("Warning: GEMINI_API_KEY not found. Skipping LLM evaluation.")
        return [0] * len(search_results)

    formatted_results = []
    for i, result in enumerate(search_results, 1):
        formatted_results.append(f"{i}. {result['title']}")

    prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:

Query: "{query}"

Results:
{chr(10).join(formatted_results)}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers other than 0, 1, 2, or 3.

Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

[2, 0, 3, 2, 0, 1]"""
    
    response = client.models.generate_content(model=model, contents=prompt)
    judging_text = (response.text or "[]").strip()
    parsed_scores = json.loads(judging_text)

    if len(parsed_scores) != len(search_results):
        raise ValueError(f"LLM response parsing error. Expected {len(search_results)} scores, got {len(parsed_scores)}. Response: {parsed_scores}")
    
    return list(map(int, parsed_scores))