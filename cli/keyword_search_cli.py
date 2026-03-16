#!/usr/bin/env python3

import argparse
from operator import index

from lib.search_utils import BM25_B, BM25_K1

from lib.keyword_search import (
    bm25_idf_command,
    bm25_search_command,
    bm25_tf_command,
    idf_command,
    search_command,
    build_command,
    tf_command,
    tfidf_command,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("build", help="Build inverted index from movies dataset")

    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")
    
    bm25search_parser = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring")
    bm25search_parser.add_argument("query", type=str, help="Search query")
    
    bm25_tf_parser = subparsers.add_parser(
        "bm25tf", help="Get BM25 TF score for a given document ID and term"
    )
    
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs='?', default=BM25_K1, help="Tunable BM25 K1 parameter")    
    bm25_tf_parser.add_argument("b", type=float, nargs='?', default=BM25_B, help="Tunable BM25 b parameter")
    
    idf_parser = subparsers.add_parser("idf", help="Calculate IDF values for terms in inverted index")
    idf_parser.add_argument("term", type=str, help="Term to calculate IDF for")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    tf_parser = subparsers.add_parser(
        "tf", help="Get term frequency for a specific term"
    )
    
    tf_parser.add_argument("doc_id", type=int, help="Document ID to get frequency for")
    tf_parser.add_argument("term", type=str, help="Term to get frequency for")

    tf_idf_parser = subparsers.add_parser("tfidf", help="Calculate TF-IDF for a specific term in a document")
    tf_idf_parser.add_argument("doc_id", type=int, help="Document ID to calculate TF-IDF for")
    tf_idf_parser.add_argument("term", type=str, help="Term to calculate TF-IDF for")

    args = parser.parse_args()  

    match args.command:
        case "build":
            print("Building inverted index...")
            build_command()
            print("Inverted index built successfully.")

        case "bm25idf":
            bm25_idf = bm25_idf_command(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25_idf:.2f}")

        case "bm25search":
            print("Searching for:", args.query)
            results = bm25_search_command(args.query)
            for i, res in enumerate(results, 1):
                print(f"{i}. ({res['id']}) {res['title']} - Score: {res['score']:.2f}")

        case "bm25tf":
            bm25_tf = bm25_tf_command(args.doc_id, args.term, args.k1, args.b)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25_tf:.2f}")

        case "idf":
            print(f"Calculating IDF for term: {args.term}")
            idf_value = idf_command(args.term)
            print(f"Inverse document frequency of '{args.term}': {idf_value:.2f}")

        case "search":
            print("Searching for:", args.query)

            results = search_command(args.query)
            for i, movie in enumerate(results, start=1):
                print(f"{i}. {movie['title']})")

        case "tf":
            frequency = tf_command(args.doc_id, args.term)
            print(f"Term frequency of '{args.term}' in document '{args.doc_id}': {frequency}")

        case "tfidf":
            tf_idf = tfidf_command(args.doc_id, args.term)
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")
            
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
