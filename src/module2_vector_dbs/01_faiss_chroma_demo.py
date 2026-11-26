"""
Course 2, Module 2 Demo: FAISS & Chroma Overview
Video: C2M2_02 - FAISS & Chroma Overview

Demonstrates:
- Building a FAISS index with LangChain integration
- Saving and loading FAISS indexes to disk
- Building a Chroma collection with metadata filtering
- Comparing FAISS vs Chroma for TechGear Shop product search

Requirements: langchain, langchain-openai, langchain-community,
              faiss-cpu, chromadb, python-dotenv
"""

# Fix OpenMP duplicate library error on macOS (conda + system libomp conflict)
# Must be set before ANY imports that may load native libraries
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json

from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

load_dotenv()

# NOTE: lines ~30-33 were not visible in the clips; EMBEDDING_MODEL is used below.
EMBEDDING_MODEL = "text-embedding-3-small"


# =============================================================================
# STEP 1: Load Documents
# =============================================================================

def load_product_documents(file_path: str) -> list[Document]:
    """Load TechGear Shop products as LangChain Documents."""
    with open(file_path) as f:
        products = json.load(f)

    documents = []
    for product in products:
        content = f"""Product: {product['name']}
Brand: {product['brand']}
Price: ${product['price']}
Category: {product['category']}
Description: {product['description']}
Features: {', '.join(product['features'])}"""

        documents.append(Document(
            page_content=content,
            metadata={
                "product_id": product["id"],
                "brand": product["brand"],
                "category": product["category"],
                "price": product["price"],
            }
        ))

    return documents


# =============================================================================
# STEP 2: FAISS - Build, Search, Save, Load
# =============================================================================

def build_faiss_index(documents: list[Document]) -> FAISS:
    """Create a FAISS vector store from documents."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    print(f"FAISS index created with {len(documents)} documents")
    return vector_store


def save_and_load_faiss(vector_store: FAISS, save_path: str) -> FAISS:
    """Demonstrate saving and loading a FAISS index."""
    # Save index to disk
    vector_store.save_local(save_path)
    print(f"FAISS index saved to '{save_path}/'")

    # Load index from disk
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    loaded_store = FAISS.load_local(
        save_path,
        embeddings,
        allow_dangerous_deserialization=True  # Required for pickle
    )
    print(f"FAISS index loaded from '{save_path}/'")

    return loaded_store


# =============================================================================
# STEP 3: Chroma - Build with Native Metadata Filtering
# =============================================================================

def build_chroma_collection(documents: list[Document]) -> Chroma:
    """Create a Chroma vector store with persistent storage."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    persist_dir = os.path.join(os.path.dirname(__file__), "chroma_db")

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="techgear_products",
        # NOTE: added (not in video) - fixed ids so re-runs upsert instead of duplicating
        ids=[f"product_{i}" for i in range(len(documents))],
    )

    print(f"Chroma collection created with {len(documents)} documents")
    return vector_store


# =============================================================================
# DEMO EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("FAISS & CHROMA DEMO - TechGear Shop Product Search")
    print("=" * 60)

    # Load product data
    data_path = os.path.join(os.path.dirname(__file__), "data", "products.json")
    documents = load_product_documents(data_path)
    print(f"\nLoaded {len(documents)} products")

    # --- FAISS Demo ---
    print("\n" + "=" * 60)
    print("PART 1: FAISS")
    print("=" * 60)

    faiss_store = build_faiss_index(documents)

    # Similarity search
    print("\n--- FAISS Similarity Search ---")
    query = "best headphones for blocking airplane noise"
    results = faiss_store.similarity_search(query, k=3)
    for i, doc in enumerate(results, 1):
        print(f"\n  {i}. [{doc.metadata['brand']}] {doc.page_content[:80]}...")

    # Similarity search with scores
    print("\n--- FAISS Search with Scores ---")
    results_with_scores = faiss_store.similarity_search_with_score(query, k=3)
    for doc, score in results_with_scores:
        print(f"  Score: {score:.4f} | {doc.metadata['brand']} - {doc.metadata['category']}")

    # Save and reload
    index_path = os.path.join(os.path.dirname(__file__), "faiss_product_index")
    loaded_store = save_and_load_faiss(faiss_store, index_path)

    # Verify loaded index works
    print("\n--- Verify Loaded Index ---")
    results = loaded_store.similarity_search("wireless earbuds", k=2)
    for doc in results:
        print(f"  {doc.metadata['brand']} - {doc.metadata['category']}")

    # --- Chroma Demo ---
    print("\n" + "=" * 60)
    print("PART 2: CHROMA")
    print("=" * 60)

    chroma_store = build_chroma_collection(documents)

    # Basic similarity search
    print("\n--- Chroma Similarity Search ---")
    results = chroma_store.similarity_search("premium wireless headphones", k=3)
    for i, doc in enumerate(results, 1):
        print(f"\n  {i}. [{doc.metadata['brand']}] {doc.page_content[:80]}...")

    # Metadata filtering - Chroma's native strength
    print("\n--- Chroma Metadata Filtering ---")

    # Filter by category
    results = chroma_store.similarity_search(
        "best audio quality",
        k=3,
        filter={"category": "headphones"}
    )
    print("  Headphones only:")
    for doc in results:
        print(f"    {doc.metadata['brand']} - ${doc.metadata['price']}")

    # Filter by price (Chroma supports $lt, $gt, $lte, $gte)
    results = chroma_store.similarity_search(
        "wireless audio",
        k=3,
        filter={"price": {"$lte": 300}}
    )
    print("\n  Under $300:")
    for doc in results:
        print(f"    {doc.metadata['brand']} - ${doc.metadata['price']}")

    # --- Comparison ---
    print("\n" + "=" * 60)
    print("FAISS vs CHROMA COMPARISON")
    print("=" * 60)

    test_query = "noise canceling headphones under $400"

    print(f"\nQuery: '{test_query}'")

    print("\n  FAISS results (no metadata filtering):")
    faiss_results = faiss_store.similarity_search(test_query, k=3)
    for doc in faiss_results:
        print(f"    {doc.metadata['brand']} - ${doc.metadata['price']}")

    print("\n  Chroma results (with price filter $lte 400):")
    chroma_results = chroma_store.similarity_search(
        test_query, k=3, filter={"price": {"$lte": 400}}
    )
    for doc in chroma_results:
        print(f"    {doc.metadata['brand']} - ${doc.metadata['price']}")


# Expected output (from the video):
# Loaded 8 products
# PART 1: FAISS
# FAISS index created with 8 documents
# --- FAISS Similarity Search ---
#   1. [Bose] Product: Bose QuietComfort Ultra ...
#   2. [Sony] Product: Sony WH-1000XM5 ...
#   3. [Samsung] Product: Samsung Galaxy Buds 2 Pro ...
# --- FAISS Search with Scores ---
#   Score: 0.9977 | Bose - headphones
#   Score: 1.1127 | Sony - headphones
#   Score: 1.2273 | Samsung - earbuds
# --- Verify Loaded Index ---
#   Samsung - earbuds
#   Apple - earbuds
# PART 2: CHROMA
# Chroma collection created with 8 documents
# --- Chroma Similarity Search ---
#   1. [Sony] ...  2. [Bose] ...  3. [Samsung] ...
#   Under $300: ... Samsung - $179.99, Logitech - $99.99
# FAISS vs CHROMA COMPARISON
# Query: 'noise canceling headphones under $400'
#   FAISS results (no metadata filtering):
#     Bose - $429.99
#     Sony - $349.99
#     Apple - $249.99
#   Chroma results (with price filter $lte 400):
#     Sony - $349.99
#     Apple - $249.99
#     Samsung - $179.99
