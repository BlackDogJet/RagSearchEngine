import argparse

from lib.describe_image import describe_image


def main():
    parser = argparse.ArgumentParser(description="Describe Image CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    parser.add_argument("--image", type=str, help="Path to the image file", required=True)
    parser.add_argument("--query", type=str, help="Query to ask about the image", required=True)

    args = parser.parse_args()

    image = args.image
    query = args.query
    response = describe_image(image, query)

    print(f"Rewritten query: {response.text.strip()}")
    if response.usage_metadata is not None:
        print(f"Total tokens:    {response.usage_metadata.total_token_count}")


if __name__ == "__main__":
    main()