import argparse

from lib.augmented_generation import question_search, rag_search, summarize_search, citations_search

from lib.search_utils import DEFAULT_SEARCH_LIMIT


def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )

    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarize_parser = subparsers.add_parser(
        "summarize", help="Summarize the top search results without generating an answer"
    )

    summarize_parser.add_argument("query", type=str, help="Search query for summarization")
    summarize_parser.add_argument(
        "--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Number of top search results to summarize"
    )

    citations_parser = subparsers.add_parser(
        "citations", help="Generate a response with citations to the retrieved documents"
    )

    citations_parser.add_argument("query", type=str, help="Search query for citation generation")
    citations_parser.add_argument(
        "--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Number of top search results to include in citations"
    )

    question_parser = subparsers.add_parser(
        "question", help="Answer a question based on retrieved documents without showing the search results"
    )

    question_parser.add_argument("question", type=str, help="Question to answer based on retrieved documents")
    
    question_parser.add_argument(
        "--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Number of top search results to use for question answering"
    )

    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query
            search_results = rag_search(query)

            print("Search Results:")
            for result in search_results["results"]:
                print(f"  - {result['title']}")

            print(f"\nRAG Response:\n{search_results['answer']}")

        case "summarize":
            query = args.query
            limit = args.limit
            search_results = summarize_search(query, limit=limit)

            print("Search Results:")
            for result in search_results["results"]:
                print(f"  - {result['title']}")

            print(f"\nLLM Summary:\n{search_results['answer']}")

        case "citations":
            query = args.query
            limit = args.limit
            search_results = citations_search(query, limit=limit)

            print("Search Results:")
            for result in search_results["results"]:
                print(f"  - {result['title']}")

            print(f"\nLLM Summary:\n{search_results['answer']}")

        case "question":
            question = args.question
            limit = args.limit
            search_results = question_search(question, limit=limit)

            print("Search Results:")
            for result in search_results["results"]:
                print(f"  - {result['title']}")

            print(f"\nAnswer:\n{search_results['answer']}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()