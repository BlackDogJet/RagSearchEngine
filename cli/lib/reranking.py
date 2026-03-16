import os
import json
import time


from typing import Optional
from decimal import Decimal

from dotenv import load_dotenv
from google import genai
from sentence_transformers import CrossEncoder, CrossEncoder, SentenceTransformer

from .search_utils import DEFAULT_SEARCH_LIMIT

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable not set")

client = genai.Client(api_key=api_key)
model = "gemini-2.5-flash"


def individual_rerank(documents: list[dict], query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    scored_documents = []

    for document in documents:
        prompt = f"""Rate how well this movie matches the search query.

Query: "{query}"
Movie: {document.get("title", "")} - {document.get("document", "")}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Output ONLY the number in your response, no other text or explanation.

Score:"""

        response = client.models.generate_content(model=model, contents=prompt)
        score = float(Decimal((response.text or "0.0").strip().strip('"')))
        scored_documents.append({**document, "individual_score": score})
        time.sleep(3)

    sorted_results = sorted(scored_documents, key=lambda x: x["individual_score"], reverse=True)

    return sorted_results[:limit]


def batch_rerank(documents: list[dict], query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    if not documents:
        return []

    doc_map = {}
    doc_list = []
    for doc in documents:
        doc_id = doc["id"]
        doc_map[doc_id] = doc
        doc_list.append(
            f"{doc_id}: {doc.get('title', '')} - {doc.get('document', '')[:200]}"
        )

    doc_list_str = "\n".join(doc_list)

    prompt = f"""Rank the movies listed below by relevance to the following search query.

Query: "{query}"

Movies:
{doc_list_str}

Return ONLY the movie IDs in order of relevance (best match first). Return a valid JSON list, nothing else.

For example:
[75, 12, 34, 2, 1]

Ranking:"""
    
    response = client.models.generate_content(model=model, contents=prompt)
    ranking_text = (response.text or "[]").strip()
    parsed_ids = json.loads(ranking_text)

    reranked = []
    for i, doc_id in enumerate(parsed_ids):
        if doc_id in doc_map:
            reranked.append({**doc_map[doc_id], "batch_rank": i + 1})
    
    return reranked[:limit]


def cross_encoder_rerank(documents: list[dict], query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    pairs = []
    for document in documents:
        pairs.append([query, f"{document.get('title', '')} {document.get('description', '')}"])

    cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
    scores = cross_encoder.predict(pairs)

    for i, document in enumerate(documents):
        document["cross_encoder_score"] = scores[i]

    return sorted(documents, key=lambda x: x["cross_encoder_score"], reverse=True)[:limit]


def rerank_query(
        documents: list[dict],
        query: str,
        method: Optional[str] = "batch",
        limit: int = DEFAULT_SEARCH_LIMIT
    ) -> list[dict]:
    match method:
        case "individual":
            return individual_rerank(documents, query, limit)

        case "batch":
            return batch_rerank(documents, query, limit)
        
        case "cross_encoder":
            return cross_encoder_rerank(documents, query, limit)

        case _:
            return documents[:limit]
