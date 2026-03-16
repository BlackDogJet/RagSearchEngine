import os
from urllib import response

from .search_utils import (
    RRF_K,
    SEARCH_MULTIPLIER,
    DEFAULT_SEARCH_LIMIT,
    load_movies,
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


def generate_answer(search_results: list, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> str:
    context = "\n".join([f"{result['title']}: {result['description']}\n\n" for result in search_results[:limit]])

    prompt = f"""Hoopla is a streaming service for movies. You are a RAG agent that provides a human answer
to the user's query based on the documents that were retrieved during search. Provide a comprehensive
answer that addresses the user's query.
a

Query: {query}

Documents:
{context}
"""

    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()


def generate_summary(search_results: list, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> str:
    context = "\n".join([f"{result['title']}: {result['description']}\n\n" for result in search_results][:limit])

    prompt = f"""
Provide information useful to this query by synthesizing information from multiple search results in detail.
The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
This should be tailored to Hoopla users. Hoopla is a movie streaming service.
Query: {query}
Search Results:
{context}
Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:
"""

    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()


def generate_citations(search_results: list, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> str:
    context = "\n".join([f"{result['title']}: {result['description']}\n\n" for result in search_results][:limit])

    prompt = prompt = f"""Answer the question or provide information based on the provided documents.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

If not enough information is available to give a good answer, say so but give as good of an answer as you can while citing the sources you have.

Query: {query}

Documents:
{context}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources using [1], [2], etc. format when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the documents, say "I don't have enough information"
- Be direct and informative

Answer:"""

    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()


def question_response(search_results: list, question: str, limit: int = DEFAULT_SEARCH_LIMIT) -> str:
    context = "\n".join([f"{result['title']}: {result['description']}\n\n" for result in search_results][:limit])

    prompt = f"""Answer the user's question based on the provided movies that are available on Hoopla.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

Question: {question}

Documents:
{context}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""

    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()


def rag_search(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> dict:
    movies = load_movies()
    hybrid_search = HybridSearch(movies)
    
    results = hybrid_search.rrf_search(query, k=RRF_K, limit=limit * SEARCH_MULTIPLIER)

    if not results:
        return {
            "query": query,
            "search_results": [],
            "error": "No results found",
        }
    
    answer = generate_answer(results, query, limit)

    return {
        "query": query,
        "results": results[:limit],
        "answer": answer,
    }


def summarize_search(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> dict:
    movies = load_movies()
    hybrid_search = HybridSearch(movies)
    
    results = hybrid_search.rrf_search(query, k=RRF_K, limit=limit * SEARCH_MULTIPLIER)

    if not results:
        return {
            "query": query,
            "search_results": [],
            "error": "No results found",
        }
    
    answer = generate_summary(results, query, limit)

    return {
        "query": query,
        "results": results[:limit],
        "answer": answer,
    }


def citations_search(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> dict:
    movies = load_movies()
    hybrid_search = HybridSearch(movies)
    
    results = hybrid_search.rrf_search(query, k=RRF_K, limit=limit * SEARCH_MULTIPLIER)

    if not results:
        return {
            "query": query,
            "search_results": [],
            "error": "No results found",
        }
    
    answer = generate_citations(results, query, limit)

    return {
        "query": query,
        "results": results[:limit],
        "answer": answer,
    }


def question_search(question: str, limit: int = DEFAULT_SEARCH_LIMIT) -> dict:
    movies = load_movies()
    hybrid_search = HybridSearch(movies)
    
    results = hybrid_search.rrf_search(question, k=RRF_K, limit=limit * SEARCH_MULTIPLIER)

    if not results:
        return {
            "query": question,
            "search_results": [],
            "error": "No results found",
        }
    
    answer = question_response(results, question, limit)

    return {
        "query": question,
        "results": results[:limit],
        "answer": answer,
    }