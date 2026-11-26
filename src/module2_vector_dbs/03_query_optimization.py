"""
Course 2, Module 2 Demo: Query Optimization Techniques
Video: C2M2_04 - Query Optimization Techniques

Demonstrates:
- Query expansion using LLM
- Metadata filtering for precision
- Query transformation (HyDE, step-back, decompose)
- Combining techniques for optimal retrieval

Requirements: langchain, langchain-openai, langchain-community,
              faiss-cpu, python-dotenv
"""

# Fix OpenMP duplicate library error on macOS (conda + system libomp conflict)
# Must be set before ANY imports that may load native libraries
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
# NOTE: video uses gpt-4 (temperature 0.3 / 0). Swapped for the cheapest model;
# gpt-5-nano only accepts temperature=1.
CHAT_MODEL = "gpt-5-nano"


# =============================================================================
# SETUP: Load Products and Build Vector Store
# =============================================================================

def setup_vector_store() -> FAISS:
    """Load products and create FAISS vector store."""
    data_path = os.path.join(os.path.dirname(__file__), "data", "products.json")
    with open(data_path) as f:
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

    # NOTE: inferred (cut off in the clips)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.from_documents(documents, embeddings)
    print(f"Vector store ready with {len(documents)} products")
    return vector_store


# =============================================================================
# TECHNIQUE 1: Query Expansion
# =============================================================================

def expand_query(original_query: str) -> list[str]:
    """Generate multiple search queries from user input using LLM."""
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=1)

    prompt = f"""Generate 3 different search queries that capture
the same intent as: "{original_query}"

Return ONLY a JSON list of strings. No explanation.
Focus on different phrasings and related terms."""

    try:
        response = llm.invoke(prompt)
        queries = json.loads(response.content)
        return [original_query] + queries
    except Exception as e:
        print(f"Query expansion error: {e}")
        return [original_query]


def search_with_expansion(vector_store: FAISS, query: str,
                          k: int = 3) -> list[Document]:
    """Search using expanded queries and merge results."""
    expanded = expand_query(query)
    print(f"  Expanded '{query}' into {len(expanded)} queries:")
    for q in expanded:
        print(f"    - {q}")

    # Collect results from all queries, deduplicate by content
    seen_content = set()
    all_results = []

    for q in expanded:
        results = vector_store.similarity_search(q, k=k)
        for doc in results:
            content_key = doc.page_content[:100]
            if content_key not in seen_content:
                seen_content.add(content_key)
                all_results.append(doc)

    return all_results[:k]


# =============================================================================
# TECHNIQUE 2: Metadata Filtering
# =============================================================================

def search_with_filters(vector_store: FAISS, query: str,
                        category: str = None, max_price: float = None,
                        brand: str = None, k: int = 3) -> list[Document]:
    """Search with metadata pre-filtering."""
    # Build filter function for FAISS
    def filter_fn(metadata: dict) -> bool:
        if category and metadata.get("category") != category:
            return False
        if max_price and metadata.get("price", 0) > max_price:
            return False
        if brand and metadata.get("brand") != brand:
            return False
        return True

    # FAISS uses filter function via similarity_search
    results = vector_store.similarity_search(
        query, k=k, filter=filter_fn
    )

    return results


# =============================================================================
# TECHNIQUE 3: Query Transformation (HyDE)
# =============================================================================

def transform_query_hyde(query: str) -> str:
    """HyDE: Generate a hypothetical document that answers the query."""
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=1)

    prompt = f"""Imagine a product listing that would perfectly answer
this customer question: "{query}"

Write a short product description (2-3 sentences) that such a
listing might contain. Include specific features and specs."""

    try:
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        print(f"HyDE transformation error: {e}")
        return query


def search_with_hyde(vector_store: FAISS, query: str,
                     k: int = 3) -> list[Document]:
    """Search using HyDE-transformed query."""
    hyde_doc = transform_query_hyde(query)
    print(f"  HyDE document: {hyde_doc[:100]}...")

    # Search using the hypothetical document instead of the question
    results = vector_store.similarity_search(hyde_doc, k=k)
    return results


# =============================================================================
# DEMO EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("QUERY OPTIMIZATION DEMO - TechGear Shop")
    print("=" * 60)

    vector_store = setup_vector_store()

    # --- Baseline: Simple search ---
    print("\n" + "=" * 60)
    print("BASELINE: Simple Similarity Search")
    print("=" * 60)

    query = "good headphones for planes"
    results = vector_store.similarity_search(query, k=3)
    print(f"\nQuery: '{query}'")
    for i, doc in enumerate(results, 1):
        print(f"  {i}. {doc.metadata['brand']} - {doc.metadata['category']}")

    # --- Technique 1: Query Expansion ---
    print("\n" + "=" * 60)
    print("TECHNIQUE 1: Query Expansion")
    print("=" * 60)

    print(f"\nQuery: '{query}'")
    expanded_results = search_with_expansion(vector_store, query, k=3)
    print("\n  Results:")
    for i, doc in enumerate(expanded_results, 1):
        print(f"    {i}. {doc.metadata['brand']} - ${doc.metadata['price']}")

    # --- Technique 2: Metadata Filtering ---
    print("\n" + "=" * 60)
    print("TECHNIQUE 2: Metadata Filtering")
    print("=" * 60)

    # Filter by category
    print("\nFilter: headphones only")
    results = search_with_filters(
        vector_store, "best audio quality", category="headphones"
    )
    for doc in results:
        print(f"  {doc.metadata['brand']} - ${doc.metadata['price']}")

    # Filter by price
    print("\nFilter: under $300")
    results = search_with_filters(
        vector_store, "wireless audio", max_price=300
    )
    for doc in results:
        print(f"  {doc.metadata['brand']} - ${doc.metadata['price']}")

    # Filter by brand
    print("\nFilter: Sony only")
    results = search_with_filters(
        vector_store, "noise cancellation", brand="Sony"
    )
    for doc in results:
        print(f"  {doc.metadata['brand']} - ${doc.metadata['price']}")

    # --- Technique 3: HyDE ---
    # NOTE: section header inferred (cut off in the clips)
    print("\n" + "=" * 60)
    print("TECHNIQUE 3: HyDE (Hypothetical Document Embedding)")
    print("=" * 60)

    query = "best headphones for noisy offices"
    print(f"\nQuery: '{query}'")
    hyde_results = search_with_hyde(vector_store, query, k=3)
    print("\n  Results:")
    for i, doc in enumerate(hyde_results, 1):
        print(f"    {i}. {doc.metadata['brand']} - ${doc.metadata['price']}")

    # --- Combined: Metadata + Expansion ---
    print("\n" + "=" * 60)
    print("COMBINED: Metadata Filtering + Query Expansion")
    print("=" * 60)

    query = "comfortable wireless audio under $300"
    print(f"\nQuery: '{query}'")
    expanded = expand_query(query)
    seen = set()
    combined_results = []
    for q in expanded:
        results = search_with_filters(
            vector_store, q, max_price=300, k=3
        )
        for doc in results:
            key = doc.metadata["product_id"]
            if key not in seen:
                seen.add(key)
                combined_results.append(doc)

    print("\n  Results (expanded + price filtered):")
    for i, doc in enumerate(combined_results[:3], 1):
        print(f"    {i}. {doc.metadata['brand']} - ${doc.metadata['price']}")


# Expected output (from the video, so far):
# Vector store ready with 8 products
# BASELINE: Query: 'good headphones for planes' -> 1. Bose - headphones 2. Sony - headphones 3. Samsung - earbuds
# TECHNIQUE 1: Expanded 'good headphones for planes' into 4 queries:
#     - good headphones for planes / best noise cancelling headphones for air travel /
#       top-rated headphones for flying / recommended headphones for airplane use
#   Results: 1. Bose - $429.99 2. Sony - $349.99 3. Samsung - $179.99
# TECHNIQUE 2: headphones only -> Bose $429.99, Sony $349.99
#   under $300 -> Apple $249.99, Samsung $179.99, Logitech $99.99
#   Sony only -> Sony $349.99
# TECHNIQUE 3 (HyDE): 'best headphones for noisy offices'
#   HyDE document: The Bose QuietComfort 35 II Wireless Bluetooth Headphones are perfect for noisy offices, featuring w...
#   Results: 1. Bose - $429.99 2. Sony - $349.99 3. Samsung - $179.99
# COMBINED: Query: 'comfortable wireless audio under $300' -> Results (expanded + price filtered): (not shown yet)
