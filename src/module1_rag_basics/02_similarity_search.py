"""
Course 2, Module 1 Demo: Semantic Search
Video: C2M1_03 - Embeddings in Action

Demonstrates:
- Building a simple semantic search engine from scratch
- Indexing TechGear Shop product catalog
- Querying by meaning, not keywords

Requirements: openai, python-dotenv, numpy
"""

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()
EMBEDDING_MODEL = "text-embedding-3-small"


def get_embedding(text: str, model: str = EMBEDDING_MODEL) -> list[float]:
    """Convert text to a vector embedding using OpenAI's API."""
    try:
        response = client.embeddings.create(input=text, model=model)
        return response.data[0].embedding
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return []


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Calculate cosine similarity between two embedding vectors."""
    v1, v2 = np.array(vec1), np.array(vec2)
    dot_product = np.dot(v1, v2)
    norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(dot_product / (norm1 * norm2))


# =============================================================================
# SECTION 1: SimpleSemanticSearch Class
# =============================================================================

class SimpleSemanticSearch:
    """A minimal semantic search engine using OpenAI embeddings."""

    def __init__(self):
        self.documents: list[str] = []
        self.embeddings: list[list[float]] = []

    def add_documents(self, docs: list[str]) -> None:
        """Index documents by generating embeddings for each."""
        for doc in docs:
            embedding = get_embedding(doc)
            if embedding:
                self.documents.append(doc)
                self.embeddings.append(embedding)
        print(f"Indexed {len(self.documents)} documents")

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Find the most semantically similar documents to a query."""
        query_embedding = get_embedding(query)
        if not query_embedding:
            return []

        similarities = [
            cosine_similarity(query_embedding, emb)
            for emb in self.embeddings
        ]

        # Get top-k indices sorted by similarity (highest first)
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        return [
            {"document": self.documents[i], "score": round(similarities[i], 4)}
            for i in top_indices
        ]


# =============================================================================
# SECTION 2: Demo - TechGear Shop Product Search
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("SEMANTIC SEARCH DEMO - TechGear Shop Catalog")
    print("=" * 60)

    # Initialize search engine
    search = SimpleSemanticSearch()

    # Add product catalog
    products = [
        "Sony WH-1000XM5 - Premium wireless headphones with industry-leading noise cancellation",
        "Apple AirPods Pro 2 - Compact earbuds with adaptive transparency and spatial audio",
        "Bose QuietComfort Ultra - Over-ear headphones with immersive spatial audio",
        "Samsung Galaxy Buds 2 Pro - True wireless earbuds with 360 audio",
        "MacBook Pro 16-inch - Professional laptop with M3 Max chip",
        "Dell XPS 15 - Windows laptop with OLED display",
        "Logitech MX Master 3S - Advanced wireless mouse with MagSpeed scrolling",
        "Samsung T7 Shield - Rugged portable SSD with fast transfer speeds",
    ]

    print("\nIndexing product catalog...")
    search.add_documents(products)

    # --- Query 1: Semantic understanding ---
    print("\n--- Query 1: 'best headphones for blocking airplane noise' ---")
    results = search.search("best headphones for blocking airplane noise", top_k=3)
    for i, r in enumerate(results, 1):
        print(f"  {i}. [{r['score']}] {r['document']}")

    # --- Query 2: Different phrasing, same intent ---
    print("\n--- Query 2: 'wireless earbuds for working out' ---")
    results = search.search("wireless earbuds for working out", top_k=3)
    for i, r in enumerate(results, 1):
        print(f"  {i}. [{r['score']}] {r['document']}")

    # --- Query 3: Cross-category ---
    print("\n--- Query 3: 'portable storage for travel' ---")
    results = search.search("portable storage for travel", top_k=3)
    for i, r in enumerate(results, 1):
        print(f"  {i}. [{r['score']}] {r['document']}")

    # --- Query 4: Specific need ---
    print("\n--- Query 4: 'laptop for software development' ---")
    results = search.search("laptop for software development", top_k=3)
    for i, r in enumerate(results, 1):
        print(f"  {i}. [{r['score']}] {r['document']}")


# Expected output (from the video):
# --- Query 1: 'best headphones for blocking airplane noise' ---
#   1. [0.4857] Sony WH-1000XM5 - Premium wireless headphones with industry-leading noise cancellation
#   2. [0.4466] Bose QuietComfort Ultra - Over-ear headphones with immersive spatial audio
#   3. [0.3996] Apple AirPods Pro 2 - Compact earbuds with adaptive transparency and spatial audio
# --- Query 2: 'wireless earbuds for working out' ---
#   1. [0.5196] Samsung Galaxy Buds 2 Pro - True wireless earbuds with 360 audio
#   2. [0.4265] Apple AirPods Pro 2 - Compact earbuds with adaptive transparency and spatial audio
#   3. [0.382] Bose QuietComfort Ultra - Over-ear headphones with immersive spatial audio
# --- Query 3: 'portable storage for travel' ---
#   1. [0.3815] Samsung T7 Shield - Rugged portable SSD with fast transfer speeds
#   2. [0.2115] Apple AirPods Pro 2 - Compact earbuds with adaptive transparency and spatial audio
#   3. [0.2103] MacBook Pro 16-inch - Professional laptop with M3 Max chip
# --- Query 4: 'laptop for software development' ---
#   1. [0.4325] MacBook Pro 16-inch - Professional laptop with M3 Max chip
#   2. [0.4274] Dell XPS 15 - Windows laptop with OLED display
#   3. [0.2723] Samsung T7 Shield - Rugged portable SSD with fast transfer speeds
