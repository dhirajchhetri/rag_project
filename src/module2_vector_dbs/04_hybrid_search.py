"""
Course 2, Module 2 Demo: Hybrid Search - Combining Vector & Keyword
Video: C2M2_05 - Hybrid Search: Combining Vector & Keyword

Demonstrates:
- BM25 sparse retrieval for keyword matching
- Dense (vector) retrieval for semantic search
- EnsembleRetriever for hybrid search with configurable weights
- Comparing pure vector vs pure keyword vs hybrid results
- Weight tuning for optimal retrieval

Requirements: langchain, langchain-openai, langchain-community,
              faiss-cpu, rank-bm25, python-dotenv
"""

# Fix OpenMP duplicate library error on macOS (conda + system libomp conflict)
# Must be set before ANY imports that may load native libraries
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json

from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
# NOTE: the video uses langchain 1.x (`langchain_classic.retrievers.ensemble`).
# This venv has langchain 0.2, where EnsembleRetriever lives in langchain.retrievers.
try:
    from langchain_classic.retrievers.ensemble import EnsembleRetriever
except ImportError:
    from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"


# =============================================================================
# SETUP: Load Products
# =============================================================================

def load_product_documents() -> list[Document]:
    """Load TechGear Shop products as LangChain Documents."""
    # NOTE: body inferred (not visible in the clips) - same format as earlier demos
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

    return documents


# =============================================================================
# STEP 1: BM25 Sparse Retriever
# =============================================================================

def create_bm25_retriever(documents: list[Document], k: int = 3) -> BM25Retriever:
    """Create a BM25 keyword-based retriever."""
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = k
    return bm25_retriever


# =============================================================================
# STEP 2: Dense (Vector) Retriever
# =============================================================================

def create_dense_retriever(documents: list[Document], k: int = 3):
    """Create a FAISS-backed dense retriever."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.from_documents(documents, embeddings)

    dense_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    return dense_retriever


# =============================================================================
# STEP 3: Hybrid Search with EnsembleRetriever
# =============================================================================

def create_hybrid_retriever(
    documents: list[Document],
    sparse_weight: float = 0.3,
    dense_weight: float = 0.7,
    k: int = 3
) -> EnsembleRetriever:
    """Create a hybrid retriever combining BM25 and vector search."""
    bm25_retriever = create_bm25_retriever(documents, k=k)
    dense_retriever = create_dense_retriever(documents, k=k)

    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[sparse_weight, dense_weight]
    )

    return hybrid_retriever


# =============================================================================
# STEP 4: Weight Tuning
# =============================================================================

def evaluate_hybrid_weights(
    documents: list[Document],
    test_queries: list[dict],
    weight_options: list[tuple]
) -> list[dict]:
    """Find optimal weights for hybrid search."""
    results = []

    for weights in weight_options:
        retriever = create_hybrid_retriever(
            documents,
            sparse_weight=weights[0],
            dense_weight=weights[1]
        )

        score = 0
        for test in test_queries:
            docs = retriever.invoke(test["query"])
            doc_ids = [d.metadata.get("product_id") for d in docs]
            if test["expected_id"] in doc_ids[:3]:
                score += 1

        results.append({
            "weights": weights,
            "score": score / len(test_queries),
            "label": f"sparse={weights[0]}, dense={weights[1]}"
        })

    return sorted(results, key=lambda x: x["score"], reverse=True)


# =============================================================================
# DEMO EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("HYBRID SEARCH DEMO - TechGear Shop")
    print("=" * 60)

    documents = load_product_documents()
    print(f"\nLoaded {len(documents)} products")

    # Create all three retrievers
    bm25_retriever = create_bm25_retriever(documents, k=3)
    dense_retriever = create_dense_retriever(documents, k=3)
    hybrid_retriever = create_hybrid_retriever(documents, k=3)

    # --- Test 1: Exact product name (keyword strength) ---
    print("\n" + "=" * 60)
    print("TEST 1: Exact Product Name - 'Sony WH-1000XM5'")
    print("=" * 60)

    query = "Sony WH-1000XM5"

    print("\n  BM25 (keyword):")
    for doc in bm25_retriever.invoke(query):
        print(f"    {doc.metadata['brand']} - {doc.metadata['category']}")

    print("\n  Dense (vector):")
    for doc in dense_retriever.invoke(query):
        print(f"    {doc.metadata['brand']} - {doc.metadata['category']}")

    print("\n  Hybrid (0.3/0.7):")
    for doc in hybrid_retriever.invoke(query):
        print(f"    {doc.metadata['brand']} - {doc.metadata['category']}")

    # --- Test 2: Semantic query (vector strength) ---
    print("\n" + "=" * 60)
    print("TEST 2: Semantic Query - 'comfortable headphones for long flights'")
    print("=" * 60)

    query = "comfortable headphones for long flights"

    print("\n  BM25 (keyword):")
    for doc in bm25_retriever.invoke(query):
        print(f"    {doc.metadata['brand']} - {doc.metadata['category']}")

    print("\n  Dense (vector):")
    for doc in dense_retriever.invoke(query):
        print(f"    {doc.metadata['brand']} - {doc.metadata['category']}")

    print("\n  Hybrid (0.3/0.7):")
    for doc in hybrid_retriever.invoke(query):
        print(f"    {doc.metadata['brand']} - {doc.metadata['category']}")

    # --- Test 3: Mixed query (hybrid strength) ---
    print("\n" + "=" * 60)
    print("TEST 3: Mixed Query - 'Sony noise canceling under $400'")
    print("=" * 60)

    query = "Sony noise canceling under $400"

    print("\n  BM25 (keyword):")
    for doc in bm25_retriever.invoke(query):
        print(f"    {doc.metadata['brand']} - ${doc.metadata['price']}")

    print("\n  Dense (vector):")
    for doc in dense_retriever.invoke(query):
        print(f"    {doc.metadata['brand']} - ${doc.metadata['price']}")

    print("\n  Hybrid (0.3/0.7):")
    for doc in hybrid_retriever.invoke(query):
        print(f"    {doc.metadata['brand']} - ${doc.metadata['price']}")

    # --- Weight Tuning ---
    print("\n" + "=" * 60)
    print("WEIGHT TUNING")
    print("=" * 60)

    # NOTE: the video uses ids PROD-001 etc.; mapped to this data file's TG-xxx ids
    test_queries = [
        {"query": "Sony WH-1000XM5", "expected_id": "TG-001"},
        {"query": "comfortable headphones for travel", "expected_id": "TG-001"},
        {"query": "Apple earbuds", "expected_id": "TG-003"},
        {"query": "laptop for software development", "expected_id": "TG-005"},
        {"query": "portable storage drive", "expected_id": "TG-008"},
    ]

    weight_options = [
        (0.2, 0.8),
        (0.3, 0.7),
        (0.4, 0.6),
        (0.5, 0.5),
        (0.7, 0.3),
    ]

    print("\nEvaluating weight combinations...")
    results = evaluate_hybrid_weights(documents, test_queries, weight_options)
    for r in results:
        print(f"  {r['label']} -> accuracy: {r['score']:.0%}")

    print(f"\n  Best: {results[0]['label']} ({results[0]['score']:.0%})")


# Expected output (from the video):
# Loaded 8 products
# TEST 1: Exact Product Name - 'Sony WH-1000XM5'
#   BM25 (keyword): Sony - headphones, Samsung - accessories, Dell - laptops
#   Dense (vector): Sony - headphones, Bose - headphones, Samsung - earbuds
#   Hybrid (0.3/0.7): Sony - headphones, Bose - headphones, Samsung - earbuds,
#                     Samsung - accessories, Dell - laptops
# TEST 2: Semantic Query - 'comfortable headphones for long flights'
#   BM25 (keyword): Bose - headphones, Sony - headphones, Samsung - earbuds
#   Dense (vector): Bose - headphones, Sony - headphones, Samsung - earbuds
# TEST 3: Mixed Query - 'Sony noise canceling under $400'
#   BM25 (keyword): Sony - $349.99, Bose - $429.99, Samsung - $179.99
#   Dense (vector): Sony - $349.99, Bose - $429.99, Samsung - $179.99
#   Hybrid (0.3/0.7): Sony - $349.99, Bose - $429.99, Samsung - $179.99
# WEIGHT TUNING
# Evaluating weight combinations...
#   sparse=0.2, dense=0.8 -> accuracy: 100%
#   sparse=0.3, dense=0.7 -> accuracy: 100%
#   sparse=0.4, dense=0.6 -> accuracy: 100%
#   sparse=0.5, dense=0.5 -> accuracy: 100%
#   sparse=0.7, dense=0.3 -> accuracy: 100%
#   Best: sparse=0.2, dense=0.8 (100%)
