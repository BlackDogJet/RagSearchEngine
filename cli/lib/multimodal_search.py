import os

from PIL import Image
from sentence_transformers import SentenceTransformer

from .search_utils import load_movies
from .semantic_search import cosine_similarity


class MultimodalSearch:
    def __init__(self, documents: list[dict], model_name="clip-ViT-B-32") -> None:
        self.model = SentenceTransformer(model_name)
        self.documents = documents
        self.texts = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.text_embeddings = self.model.encode(self.texts)


    def generate_embedding(self, text) -> list[float]:
        if not text:
            return []
        
        return self.model.encode([text])[0]


    def embed_image(self, image_path: str) -> list[float]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        image = Image.open(image_path)
        image_ebbedding = self.model.encode([image])
        return image_ebbedding[0]
    

    def search_with_image(self, image_path: str) -> dict:
        image_embedding = self.embed_image(image_path)

        # Compute cosine similarity between text embeddings and image embedding
        similarities = []
        for i, text_embedding in enumerate(self.text_embeddings):
            # each text_embedding here is (512,)
            score = cosine_similarity(text_embedding, image_embedding)
            similarities.append((i, score))

        # Get top results based on similarity
        top_indices = sorted(range(len(similarities)), key=lambda i: similarities[i][1], reverse=True)[:5]

        results = {}
        for i in top_indices:
            doc = self.documents[i]
            results[doc["id"]] = {
                "title": doc["title"],
                "description": doc["description"],
                "similarity": similarities[i][1],
            }
        
        return results


def verify_image_embedding(image_path: str) -> None:
    search = MultimodalSearch()
    embedding = search.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")


def image_search(image_path: str) -> None:
    movies = load_movies()
    search = MultimodalSearch(movies)
    results = search.search_with_image(image_path)
    
    for i, result in enumerate(results.values(), start=1):
        print(f"{i}. {result['title']} (similarity: {result['similarity']:.3f})")
        print(f"{result['description'][:100]}...")
        print()