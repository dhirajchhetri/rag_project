"""
Course 2, Module 1 Demo: Embeddings in Action
Video: C2M1_03 - Embeddings in Action

Demonstrates:
- Generating embeddings using OpenAI's API
- Calculating cosine similarity between text vectors
- Comparing similar vs. dissimilar product descriptions

Requirements: openai, python-dotenv, numpy
"""

import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# =============================================================================
# SETUP
# =============================================================================

client = OpenAI()  # Uses OPENAI_API_KEY from .env
EMBEDDING_MODEL = "text-embedding-3-small"


# =============================================================================
# SECTION 1: Generating Embeddings
# =============================================================================

def get_embedding(text: str, model: str = EMBEDDING_MODEL) -> list[float]:
    """Convert text to a vector embedding using OpenAI's API."""
    try:
        response = client.embeddings.create(
            input=text,
            model=model
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return []


# =============================================================================
# SECTION 2: Cosine Similarity
# =============================================================================

def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Calculate cosine similarity between two embedding vectors."""
    v1 = np.array(vec1)
    v2 = np.array(vec2)
    dot_product = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(dot_product / (norm1 * norm2))


# =============================================================================
# SECTION 3: Demo - Comparing TechGear Shop Products
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("EMBEDDINGS DEMO - TechGear Shop Products")
    print("=" * 60)

    # --- Part 1: Generate an embedding ---
    print("\n--- Part 1: Generating an Embedding ---")
    sample = "Sony WH-1000XM5 - Premium wireless headphones with industry-leading noise cancellation"
    embedding = get_embedding(sample)
    print(f"Text: '{sample}'")
    print(f"Dimensions: {len(embedding)}")
    print(f"First 5 values: {[round(v, 4) for v in embedding[:5]]}")

    # --- Part 2: Compare similar vs. dissimilar products ---
    print("\n--- Part 2: Comparing Similar Products ---")
    headphones_1 = get_embedding("Sony WH-1000XM5 - Premium wireless headphones with noise cancellation")
    headphones_2 = get_embedding("Bose QuietComfort Ultra - Over-ear headphones with immersive spatial audio")
    laptop = get_embedding("MacBook Pro 16-inch - Professional laptop with M3 Max chip")
    print(f"Headphones vs Headphones: {cosine_similarity(headphones_1, headphones_2):.3f}")
    print(f"Headphones vs Laptop:     {cosine_similarity(headphones_1, laptop):.3f}")

    # --- Part 3: Semantic understanding ---
    print("\n--- Part 3: Semantic Understanding ---")
    query = "best headphones for blocking airplane noise"
    query_emb = get_embedding(query)
    sony = get_embedding("Sony WH-1000XM5 - Premium wireless headphones with industry-leading noise cancellation")
    ssd = get_embedding("Samsung T7 Shield - Rugged portable SSD with fast transfer speeds")
    print(f"Query: '{query}'")
    print(f"  vs Sony WH-1000XM5 (noise canceling): {cosine_similarity(query_emb, sony):.3f}")
    print(f"  vs Samsung T7 SSD (storage device):   {cosine_similarity(query_emb, ssd):.3f}")

    print("\nThe embedding model understands semantic meaning,")
    print("not just keyword matching.")


# Expected output (from the video; demo body above was written to match it):
# First 5 values: [0.0011, 0.0256, -0.0439, -0.0299, -0.0176]
#
# --- Part 2: Comparing Similar Products ---
# Headphones vs Headphones: 0.592
# Headphones vs Laptop:     0.195
#
# --- Part 3: Semantic Understanding ---
# Query: 'best headphones for blocking airplane noise'
#   vs Sony WH-1000XM5 (noise canceling): 0.486
#   vs Samsung T7 SSD (storage device):   0.146
#
# The embedding model understands semantic meaning,
# not just keyword matching.
