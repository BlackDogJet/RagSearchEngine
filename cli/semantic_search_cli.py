#!/usr/bin/env python3

import argparse

from lib.semantic_search import (
    search,
    chunk_text,
    embed_text,
    verify_model,
    embed_query_text,
    verify_embedding,
    semantic_chunk_text,
)

from lib.chunked_semantic_search import embed_chunks, search_chunked

from lib.search_utils import (
    MAX_CHUNK_SIZE,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP
)

def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify that the semantic search model loads correctly")
    
    subparsers.add_parser(
        "verify_embeddings", help="Verify that embeddings can be generated and loaded correctly"
    )

    subparsers.add_parser("embed_chunks", help="Generate and cache embeddings for text chunks")

    embed_parser = subparsers.add_parser("embed_text", help="Generate embedding for input text")
    embed_parser.add_argument("text", type=str, help="Text to generate embedding for")

    embed_query_parser = subparsers.add_parser("embedquery", help="Generate embedding for search query text")
    embed_query_parser.add_argument("query", type=str, help="Search query text to generate embedding for")
    
    search_parser = subparsers.add_parser("search", help="Search for similar documents based on query text")
    search_parser.add_argument("query", type=str, help="Search query text")
    search_parser.add_argument("--limit", type=int, default=5, help="Number of top results to return")

    chunk_parser = subparsers.add_parser("chunk", help="Test text chunking functionality")
    chunk_parser.add_argument("text", type=str, help="Text to chunk")

    chunk_parser.add_argument(
        "--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Maximum size of each chunk"
    )

    chunk_parser.add_argument(
        "--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP,
        help="Number of overlapping characters between chunks"
    )

    semantic_chunk_parser = subparsers.add_parser(
        "semantic_chunk", help="Test semantic text chunking functionality"
    )

    semantic_chunk_parser.add_argument("text", type=str, help="Text to chunk")
    
    semantic_chunk_parser.add_argument(
        "--max-chunk-size", type=int, default=MAX_CHUNK_SIZE, help="Maximum size of each chunk"
    )
    
    semantic_chunk_parser.add_argument(
        "--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP,
        help="Number of overlapping characters between chunks"
    )

    search_chunked_parser = subparsers.add_parser(
        "search_chunked", help="Search for similar documents based on query text using chunked embeddings"
    )

    search_chunked_parser.add_argument("query", type=str, help="Search query text")
    search_chunked_parser.add_argument("--limit", type=int, default=5, help="Number of top results to return")

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()

        case "verify_embeddings":
            verify_embedding()

        case "embedquery":
            embed_query_text(args.query)

        case "embed_text":
            embed_text(args.text)

        case "search":
            search(args.query, args.limit)

        case "chunk":
            chunk_text(args.text, args.chunk_size, args.overlap)

        case "semantic_chunk":
            semantic_chunk_text(args.text, args.max_chunk_size, args.overlap)

        case "embed_chunks":
            embeddings = embed_chunks()
            print(f"Generated {len(embeddings)} chunked embeddings")

        case "search_chunked":
            results = search_chunked(args.query, args.limit)
            print(f"Query: {results['query']}")
            print("Results:")
            for i, result in enumerate(results["results"], 1):
                print(f"\n{i}. {result['title']} (score: {result['score']:.4f})")
                print(f"   {result['document']}...")

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()