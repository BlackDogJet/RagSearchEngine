#!/usr/bin/env python3

import argparse

from lib.evaluation import judge_results
from lib.hybrid_search import hybrid_search, normalize_scores, rrf_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser(
        "normalize", help="Normalize the movie dataset and save to a new file"
    )

    normalize_parser.add_argument(
        "scores", type=float, nargs="+", help="Comma-separated list of BM25 and semantic search scores to weight the results (e.g. '0.5,0.5')"
    )

    weighted_parser = subparsers.add_parser(
        "weighted-search", help="Perform a weighted hybrid search using the specified alpha value"
    )

    weighted_parser.add_argument(
        "query", type=str, help="Search query text"
    )

    weighted_parser.add_argument(
        "--alpha", type=float, default=0.5, help="Weighting factor for BM25 vs semantic search (0.0 = all BM25, 1.0 = all semantic)"
    )

    weighted_parser.add_argument(
        "--limit", type=int, default=5, help="Number of top results to return"
    )

    rrf_parser = subparsers.add_parser(
        "rrf-search", help="Perform a Reciprocal Rank Fusion (RRF) hybrid search using the specified k value"
    )

    rrf_parser.add_argument(
        "query", type=str, help="Search query text"
    )

    rrf_parser.add_argument(
        "-k", type=int, default=60, help="Reciprocal Rank Fusion parameter (default: 60)"
    )
    
    rrf_parser.add_argument(
        "--limit", type=int, default=5, help="Number of top results to return"
    )

    rrf_parser.add_argument(
        "--enhance",
        type=str,
        choices=["spell", "rewrite", "expand"],
        help="Query enhancement method",
    )
    
    rrf_parser.add_argument(
        "--rerank-method",
        type=str,
        choices=["individual", "batch", "cross_encoder"],
        help="Reranking method to apply to the combined results (e.g. 'individual' to rerank based on individual BM25 and semantic scores)"
    )

    rrf_parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Use LLM to evaluate result relevance"
    )

    args = parser.parse_args()
    
    match args.command:
        case "normalize":
            normalized_scores = normalize_scores(args.scores)

            for score in normalized_scores:
                print(f"* {score:.4f}")
        
        case "weighted-search":
            results = hybrid_search(args.query, args.alpha, args.limit)

            for i, result in enumerate(results, 1):
                print(f"{i}. {result['title']}")
                print(f"   Hybrid Score: {result['hybrid_score']:.3f}")
                print(f"   BM25: {result['bm25_score']:.3f}, Semantic: {result['semantic_score']:.3f}")
                print(f"   {result['description'][:100]}...")

        case "rrf-search":
            search_results = rrf_search(args.query, args.k, args.enhance, args.rerank_method, args.limit)

            if search_results["enhanced_query"]:
                print(
                    f"Enhanced query ({search_results['enhance_method']}): '{search_results['original_query']}' -> '{search_results['enhanced_query']}'\n"
                )


            if search_results['reranked']:
                print(
                    f"Re-ranking top {len(search_results['results'])} results using {search_results['rerank_method']} method...\n"
                )

            print(
                f"Reciprocal Rank Fusion Results for '{search_results['query']}' (k={search_results['k']}):"
            )

    
            for i, result in enumerate(search_results['results'], 1):
                print(f"{i}. {result['title']}")

                if "individual_score" in result:
                    print(f"   Re-rank Score: {result['individual_score']:.3f}/10")

                if "batch_rank" in result:
                    print(f"   Re-rank Rank: {result.get('batch_rank', 0)}")

                if "cross_encoder_score" in result:
                    print(f"   Cross Encoder Score: {result['cross_encoder_score']:.3f}")

                print(f"   RRF Score: {result['rrf_score']:.3f}")
                print(f"   BM25 Rank: {result['bm25_rank']}, Semantic Rank: {result['semantic_rank']}")
                print(f"   {result['description'][:100]}...")
                print()                

            if args.evaluate:
                judged_scores = judge_results(args.query, search_results['results'])

                print("LLM Evaluation (0-3 relevance scale):")

                for i, (res, score) in enumerate(zip(search_results['results'], judged_scores), 1):
                    print(f"{i}. {res['title']}: {score}/3")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()