"""
Course 2, Module 2 Demo: Pinecone for Scalable RAG
Video: C2M2_03 - Pinecone for Scalable RAG

Demonstrates:
- Initializing Pinecone with serverless spec
- Upserting product vectors with metadata
- Querying with semantic search and metadata filters
- LangChain PineconeVectorStore integration
- Namespace strategy for organizing data

Requirements: langchain, langchain-openai, langchain-pinecone,
              pinecone-client, python-dotenv
"""

import json
import os
from dotenv import load_dotenv
from openai import OpenAI

from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"


# =============================================================================
# STEP 1: Initialize Pinecone
# =============================================================================

def init_pinecone(index_name: str = "techgear-products"):
    """Initialize Pinecone client and create index if needed."""
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    # Create index if it doesn't exist
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=1536,  # text-embedding-3-small dimension
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print(f"Created Pinecone index: {index_name}")
    else:
        print(f"Using existing index: {index_name}")

    index = pc.Index(index_name)
    print(f"Index stats: {index.describe_index_stats()}")
    return index


# =============================================================================
# STEP 2: Upsert Vectors with Metadata
# =============================================================================

def upsert_products(index, products: list[dict], namespace: str = "products"):
    """Embed and upsert product data to Pinecone."""
    client = OpenAI()

    vectors = []
    for product in products:
        # Create text for embedding
        text = (
            f"{product['name']} - {product['description']} "
            f"Features: {', '.join(product['features'])}"
        )

        # Generate embedding using OpenAI v1.x client
        response = client.embeddings.create(
            input=text,
            model=EMBEDDING_MODEL
        )
        embedding = response.data[0].embedding

        vectors.append({
            "id": product["id"],
            "values": embedding,
            "metadata": {
                "name": product["name"],
                "brand": product["brand"],
                "price": product["price"],
                "category": product["category"],
                "text": text,
            }
        })

    # Upsert in batches
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]
        index.upsert(vectors=batch, namespace=namespace)

    print(f"Upserted {len(vectors)} vectors to namespace '{namespace}'")


# =============================================================================
# STEP 3: Query with Filters
# =============================================================================

def search_products(index, query: str, top_k: int = 3,
                    filters: dict = None, namespace: str = "products"):
    """Search products with optional metadata filtering."""
    client = OpenAI()

    # Embed the query
    response = client.embeddings.create(
        input=query,
        model=EMBEDDING_MODEL
    )
    query_embedding = response.data[0].embedding

    # Query Pinecone
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True,
        namespace=namespace,
        filter=filters
    )

    return results


# =============================================================================
# STEP 4: LangChain Integration
# =============================================================================

def langchain_pinecone_demo(index):
    """Demonstrate LangChain PineconeVectorStore integration."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    # Create vector store from existing index
    vector_store = PineconeVectorStore(
        index=index,
        embedding=embeddings,
        text_key="text",
        namespace="products"
    )

    # Use as retriever - same interface as FAISS
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    # Search
    results = retriever.invoke("best headphones for travel")
    return results


# =============================================================================
# DEMO EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("PINECONE DEMO - TechGear Shop Cloud Vector Search")
    print("=" * 60)

    # Check for Pinecone API key
    if not os.getenv("PINECONE_API_KEY"):
        print("\n⚠️  PINECONE_API_KEY not set in .env file.")
        print("   Sign up at pinecone.io for a free API key.")
        print("   Add to .env: PINECONE_API_KEY=your-key-here")
        # NOTE: exit inferred - cut off in the clip
        raise SystemExit(1)

    # NOTE: inferred (not visible in the clips) - load products from data/products.json
    data_path = os.path.join(os.path.dirname(
        __file__), "data", "products.json")
    with open(data_path) as f:
        products = json.load(f)
    print(f"\nLoaded {len(products)} products")

    # Step 1: Initialize Pinecone
    print("\n--- Initializing Pinecone ---")
    index = init_pinecone("techgear-products")

    # Step 2: Upsert products
    print("\n--- Upserting Products ---")
    upsert_products(index, products, namespace="products")

    # NOTE: added (not in video) - a brand-new serverless index takes a few
    # seconds before upserted vectors are searchable
    import time
    time.sleep(10)

    # Step 3: Semantic search
    print("\n--- Semantic Search ---")
    results = search_products(index, "best noise canceling headphones")
    for match in results.matches:
        meta = match.metadata
        print(f"  {match.score:.3f} | {meta['name']} - ${meta['price']}")

    # Filtered search: headphones under $400
    print("\n--- Filtered Search (headphones under $400) ---")
    results = search_products(
        index,
        "premium wireless headphones",
        filters={
            "$and": [
                {"category": {"$eq": "headphones"}},
                {"price": {"$lt": 400}}
            ]
        }
    )
    for match in results.matches:
        meta = match.metadata
        print(f"  {match.score:.3f} | {meta['name']} - ${meta['price']}")

    # Filtered search: brand filter
    print("\n--- Filtered Search (Sony or Bose only) ---")
    results = search_products(
        index,
        "best audio quality",
        filters={"brand": {"$in": ["Sony", "Bose"]}}
    )
    for match in results.matches:
        meta = match.metadata
        print(f"  {match.score:.3f} | {meta['name']} ({meta['brand']})")

    # Step 4: LangChain integration
    print("\n--- LangChain PineconeVectorStore ---")
    try:
        docs = langchain_pinecone_demo(index)
        for i, doc in enumerate(docs, 1):
            # NOTE: loop body / except inferred - cut off in the clips
            print(f"  {i}. {doc.page_content[:80]}...")
    except Exception as e:
        print(f"  LangChain integration error: {e}")

    print("\n✅ Pinecone demo complete")


# Expected output (from the video):
# PINECONE DEMO - TechGear Shop Cloud Vector Search
# Loaded 8 products
# --- Initializing Pinecone ---
# Using existing index: techgear-products
# Index stats: {'dimension': 1536, 'index_fullness': 0.0, 'metric': 'cosine',
#  'namespaces': {'products': {'vector_count': 8}}, 'total_vector_count': 8, 'vector_type': 'dense'}
# --- Upserting Products ---
# Upserted 8 vectors to namespace 'products'
# --- Semantic Search ---
#   0.584 | Sony WH-1000XM5 - $349.99
#   0.555 | Bose QuietComfort Ultra - $429.99
#   0.438 | Samsung Galaxy Buds 2 Pro - $179.99
# --- Filtered Search (headphones under $400) ---
#   0.593 | Sony WH-1000XM5 - $349.99
# --- Filtered Search (Sony or Bose only) ---
#   0.468 | Bose QuietComfort Ultra (Bose)
#   0.441 | Sony WH-1000XM5 (Sony)
# --- LangChain PineconeVectorStore ---
#   1. Bose QuietComfort Ultra - Over-ear headphones with immersive spatial audio and w...
#   2. Sony WH-1000XM5 - Premium wireless headphones with industry-leading noise cancel...
#   3. Samsung Galaxy Buds 2 Pro - True wireless earbuds with 360 Audio, intelligent ac...
# ✅ Pinecone demo complete
