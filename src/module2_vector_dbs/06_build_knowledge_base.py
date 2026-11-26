"""
Course 2, Module 2 Lab: Indexing Product Knowledge Base
Video: C2M2_07 - Lab: Indexing Product Knowledge Base

Demonstrates:
- Loading multiple data sources (products, reviews, FAQs)
- Creating purpose-specific document chunks
- Building a FAISS index for local development
- Building a Pinecone index for production (optional)
- Testing retrieval with a validation suite
- Complete end-to-end knowledge base build

Requirements: langchain, langchain-openai, langchain-community,
              faiss-cpu, python-dotenv
              Optional: pinecone-client, langchain-pinecone
"""

# Fix OpenMP duplicate library error on macOS (conda + system libomp conflict)
# Must be set before ANY imports that may load native libraries
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json

from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"


# =============================================================================
# STEP 1: Load All TechGear Data Sources
# =============================================================================

def load_techgear_data(data_dir: str) -> tuple:
    """Load all TechGear Shop data sources."""
    with open(os.path.join(data_dir, "products.json")) as f:
        products = json.load(f)

    with open(os.path.join(data_dir, "reviews.json")) as f:
        reviews = json.load(f)

    with open(os.path.join(data_dir, "faqs.json")) as f:
        faqs = json.load(f)

    return products, reviews, faqs


# =============================================================================
# STEP 2: Create Document Chunks
# =============================================================================

def create_product_documents(products: list[dict]) -> list[Document]:
    """Create searchable documents from products."""
    docs = []

    for p in products:
        content = f"""{p['name']} by {p['brand']}
Price: ${p['price']} | Category: {p['category']}

{p['description']}

Key Features:
{chr(10).join('- ' + f for f in p.get('features', []))}"""

        docs.append(Document(
            page_content=content.strip(),
            metadata={
                "source": "product",
                "product_id": p["id"],
                "brand": p["brand"],
                "price": p["price"],
                "category": p["category"],
            }
        ))

    return docs


def create_review_documents(reviews: list[dict]) -> list[Document]:
    """Create searchable documents from reviews."""
    docs = []

    for r in reviews:
        content = f"""Review for {r['product_name']}
Rating: {r['rating']}/5 | Verified Purchase: {r.get('verified', False)}

{r['title']}

{r['content']}"""

        docs.append(Document(
            page_content=content.strip(),
            metadata={
                "source": "review",
                "product_id": r["product_id"],
                "rating": r["rating"],
                "verified": r.get("verified", False),
            }
        ))

    return docs


def create_faq_documents(faqs: list[dict]) -> list[Document]:
    """Create searchable documents from FAQs."""
    docs = []

    for faq in faqs:
        content = f"""Q: {faq['question']}

A: {faq['answer']}"""

        docs.append(Document(
            page_content=content.strip(),
            metadata={
                "source": "faq",
                "faq_id": faq["id"],
                "category": faq.get("category", "general"),
            }
        ))

    return docs


# =============================================================================
# STEP 3: Build FAISS Index (Local Development)
# =============================================================================

def build_faiss_index(documents: list[Document],
                      save_path: str) -> FAISS:
    """Build and save FAISS index."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    print(f"Creating embeddings for {len(documents)} documents...")
    vector_store = FAISS.from_documents(documents, embeddings)

    vector_store.save_local(save_path)
    print(f"Index saved to '{save_path}/'")

    return vector_store


# =============================================================================
# STEP 4: Build Pinecone Index (Production - Optional)
# =============================================================================

def build_pinecone_index(documents: list[Document],
                         index_name: str) -> object:
    """Build Pinecone index for production (requires API key)."""
    import time  # NOTE: added for the index-ready wait below
    from pinecone import Pinecone, ServerlessSpec
    from langchain_pinecone import PineconeVectorStore

    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        # NOTE: added - wait for a new serverless index to become ready
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    vector_store = PineconeVectorStore.from_documents(
        documents,
        embeddings,
        index_name=index_name
    )

    print(f"Indexed {len(documents)} documents to Pinecone '{index_name}'")
    return vector_store


# =============================================================================
# STEP 5: Test Retrieval
# =============================================================================

def test_knowledge_base(vector_store: FAISS,
                        test_queries: list[dict]) -> list[dict]:
    """Run test queries and validate results."""
    results = []

    for test in test_queries:
        query = test["query"]
        expected_source = test.get("expected_source")
        expected_product = test.get("expected_product")

        docs = vector_store.similarity_search(query, k=3)

        sources = [d.metadata.get("source") for d in docs]
        products = [d.metadata.get("product_id") for d in docs]

        passed = True
        if expected_source and expected_source not in sources:
            passed = False
        if expected_product and expected_product not in products:
            passed = False

        results.append({
            "query": query,
            "passed": passed,
            "top_source": sources[0] if sources else None,
            "top_result": docs[0].page_content[:80] if docs else None,
        })

    return results


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LAB: BUILDING TECHGEAR SHOP KNOWLEDGE BASE")
    print("=" * 60)

    # Step 1: Load data
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    products, reviews, faqs = load_techgear_data(data_dir)
    print(f"\nLoaded: {len(products)} products, "
          f"{len(reviews)} reviews, {len(faqs)} FAQs")

    # Step 2: Create documents
    print("\n--- Creating Documents ---")
    product_docs = create_product_documents(products)
    review_docs = create_review_documents(reviews)
    faq_docs = create_faq_documents(faqs)
    all_docs = product_docs + review_docs + faq_docs
    print(f"Total documents: {len(all_docs)} "
          f"({len(product_docs)} products, "
          f"{len(review_docs)} reviews, "
          f"{len(faq_docs)} FAQs)")

    # Step 3: Build FAISS index
    print("\n--- Building FAISS Index ---")
    index_path = os.path.join(os.path.dirname(__file__), "techgear_kb_index")
    faiss_store = build_faiss_index(all_docs, index_path)

    # Step 4: Build Pinecone index (optional)
    if os.getenv("PINECONE_API_KEY"):
        print("\n--- Building Pinecone Index ---")
        try:
            pinecone_store = build_pinecone_index(
                all_docs, "techgear-knowledge"
            )
        except Exception as e:
            print(f"Pinecone setup skipped: {e}")
    else:
        print("\n--- Pinecone skipped (no API key) ---")

    # Step 5: Test retrieval
    print("\n--- Testing Knowledge Base ---")
    # NOTE: video uses PROD-001 / PROD-005; this data uses TG-001 / TG-005
    test_queries = [
        {
            "query": "best noise canceling headphones",
            "expected_product": "TG-001",
            "expected_source": "product",
        },
        {
            "query": "comfortable for long flights",
            "expected_source": "review",
        },
        {
            "query": "under $400 wireless headphones",
            "expected_source": "product",
        },
        {
            "query": "what is the return policy",
            "expected_source": "faq",
        },
        {
            "query": "laptop for software development",
            "expected_product": "TG-005",
            "expected_source": "product",
        },
        # NOTE: 6th test was cut off in the clip - inferred
        {
            "query": "portable SSD for backups",
            "expected_product": "TG-008",
            "expected_source": "product",
        },
    ]

    results = test_knowledge_base(faiss_store, test_queries)

    # NOTE: results printing inferred from the terminal output in the video
    passed_count = sum(1 for r in results if r["passed"])
    print(f"\nResults: {passed_count}/{len(results)} tests passed\n")
    for r in results:
        mark = "✓" if r["passed"] else "✗"
        print(f"  {mark} {r['query']}")
        print(f"    Source: {r['top_source']} | {r['top_result']}")


# Expected output (from the video):
# Loaded: 8 products, 10 reviews, 8 FAQs
# --- Creating Documents ---
# Total documents: 26 (8 products, 10 reviews, 8 FAQs)
# --- Building FAISS Index ---
# Creating embeddings for 26 documents...
# Index saved to '.../techgear_kb_index/'
# --- Building Pinecone Index ---
# Indexed 26 documents to Pinecone 'techgear-knowledge'
# --- Testing Knowledge Base ---
# Results: 6/6 tests passed
#   ✓ best noise canceling headphones
#     Source: product | Sony WH-1000XM5 by Sony
# Price: $349.99 | Category: headphones
