import os
import mimetypes

from dotenv import load_dotenv

from google import genai
from google.genai import types

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable not set")

client = genai.Client(api_key=api_key)
model = "gemini-2.5-flash"


def describe_image(image: str, query: str) -> str:
    mime, _ = mimetypes.guess_type(image)
    mime = mime or "image/jpeg"

    with open(image, "rb") as f:
        image_content = f.read()

    prompt = f"""Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
- Synthesize visual and textual information
- Focus on movie-specific details (actors, scenes, style, etc.)
- Return only the rewritten query, without any additional commentary
"""

    parts = [
        prompt,
        types.Part.from_bytes(data=image_content, mime_type=mime),
        query.strip(),
    ]

    response = client.models.generate_content(model=model, contents=parts)

    return response