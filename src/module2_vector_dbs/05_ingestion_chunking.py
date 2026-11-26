"""
Course 2, Module 2 Demo: Data Ingestion & Chunking
Video: C2M2_06 - Data Ingestion & Chunking

Demonstrates:
- Fixed-size vs recursive chunking strategies
- Chunking for structured e-commerce data (products, reviews)
- Document ingestion pipeline with metadata enrichment
- Parent-child chunking for precision + context
- Comparing chunk quality across strategies

Requirements: langchain, langchain-openai, langchain-community,
              langchain-text-splitters, faiss-cpu, python-dotenv
"""

# Fix OpenMP duplicate library error on macOS (conda + system libomp conflict)
# Must be set before ANY imports that may load native libraries
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
from datetime import datetime

from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"


# =============================================================================
# STEP 1: Chunking Strategies Compared
# =============================================================================

def demo_fixed_chunking(text: str) -> list[Document]:
    """Fixed-size chunking - simple but may break mid-sentence."""
    splitter = CharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20,
        separator="\n"
    )
    chunks = splitter.create_documents([text])
    return chunks


def demo_recursive_chunking(text: str) -> list[Document]:
    """Recursive chunking - respects natural boundaries."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.create_documents([text])
    return chunks


# =============================================================================
# STEP 2: E-Commerce Chunking - Products
# =============================================================================

def chunk_product_catalog(products: list[dict]) -> list[Document]:
    """Create optimized chunks for product data."""
    documents = []

    for product in products:
        # Chunk 1: Product overview
        overview = f"""Product: {product['name']}
Brand: {product['brand']}
Price: ${product['price']}
Category: {product['category']}

{product['description']}"""

        documents.append(Document(
            page_content=overview,
            metadata={
                "type": "overview",
                "product_id": product["id"],
                "brand": product["brand"],
                "category": product["category"],
                "price": product["price"],
            }
        ))

        # Chunk 2: Features (separate for precise retrieval)
        features = f"""{product['name']} Features:
{chr(10).join('- ' + f for f in product['features'])}"""

        documents.append(Document(
            page_content=features,
            metadata={
                "type": "features",
                "product_id": product["id"],
                "brand": product["brand"],
                "category": product["category"],
                "price": product["price"],
            }
        ))

    return documents


# =============================================================================
# STEP 3: E-Commerce Chunking - Reviews
# =============================================================================

def chunk_reviews(reviews: list[dict]) -> list[Document]:
    """Create searchable documents from customer reviews."""
    documents = []

    for review in reviews:
        content = f"""Review for {review['product_name']}
Rating: {review['rating']}/5 | Verified: {review.get('verified', False)}

{review['title']}

{review['content']}"""

        documents.append(Document(
            page_content=content,
            metadata={
                "type": "review",
                "product_id": review["product_id"],
                "rating": review["rating"],
                "verified": review.get("verified", False),
            }
        ))

    return documents


# =============================================================================
# STEP 4: Ingestion Pipeline
# =============================================================================

class DocumentIngestionPipeline:
    """Complete pipeline for ingesting documents into a vector store."""

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " "]
        )
        self.documents: list[Document] = []

    def add_products(self, products: list[dict]) -> int:
        """Ingest product catalog."""
        docs = chunk_product_catalog(products)
        self.documents.extend(docs)
        print(f"  Added {len(docs)} product chunks")
        return len(docs)

    def add_reviews(self, reviews: list[dict]) -> int:
        """Ingest customer reviews."""
        docs = chunk_reviews(reviews)
        self.documents.extend(docs)
        print(f"  Added {len(docs)} review chunks")
        return len(docs)

    def add_faqs(self, faqs: list[dict]) -> int:
        """Ingest FAQ entries."""
        docs = []
        for faq in faqs:
            # NOTE: answer line inferred (cut off in the clip)
            content = f"""Q: {faq['question']}
A: {faq['answer']}"""

            docs.append(Document(
                page_content=content,
                metadata={
                    "type": "faq",
                    "faq_id": faq["id"],
                    "category": faq.get("category", "general"),
                }
            ))

        self.documents.extend(docs)
        print(f"  Added {len(docs)} FAQ chunks")
        return len(docs)

    def enrich_metadata(self) -> None:
        """Add ingestion metadata to all documents."""
        for i, doc in enumerate(self.documents):
            doc.metadata["chunk_index"] = i
            doc.metadata["ingested_at"] = datetime.now().isoformat()
            doc.metadata["word_count"] = len(doc.page_content.split())

    def build_index(self, save_path: str = None) -> FAISS:
        """Build FAISS vector store from all ingested documents."""
        self.enrich_metadata()

        print(f"\n  Building index from {len(self.documents)} documents...")
        vector_store = FAISS.from_documents(self.documents, self.embeddings)

        if save_path:
            vector_store.save_local(save_path)
            print(f"  Index saved to '{save_path}/'")

        return vector_store



# =============================================================================
# STEP 5: Parent-Child Chunking (precision + context)
# NOTE: Not shown in the clips (docstring lists it) - added implementation.
# Small child chunks are embedded for precise matching; on a hit we return
# the larger parent chunk so the LLM gets full context.
# =============================================================================

def build_parent_child_index(text: str, embeddings: OpenAIEmbeddings):
    """Split text into parent chunks, then child chunks linked by parent_id."""
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400, chunk_overlap=0, separators=["\n\n", "\n", ". ", " "]
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100, chunk_overlap=10, separators=["\n\n", "\n", ". ", " "]
    )

    parents = parent_splitter.create_documents([text])
    parent_store: dict[str, Document] = {}
    children: list[Document] = []

    for i, parent in enumerate(parents):
        parent_id = f"parent_{i}"
        parent_store[parent_id] = parent
        for child in child_splitter.split_documents([parent]):
            child.metadata["parent_id"] = parent_id
            children.append(child)

    child_index = FAISS.from_documents(children, embeddings)
    return child_index, parent_store, parents, children


def parent_child_search(query: str, child_index: FAISS,
                        parent_store: dict[str, Document], k: int = 2):
    """Search child chunks, return the unique parent chunks they belong to."""
    hits = child_index.similarity_search(query, k=k)
    seen, results = set(), []
    for hit in hits:
        pid = hit.metadata["parent_id"]
        if pid not in seen:
            seen.add(pid)
            results.append((hit, parent_store[pid]))
    return results


# =============================================================================
# DEMO EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("DATA INGESTION & CHUNKING DEMO - TechGear Shop")
    print("=" * 60)

    # --- Part 1: Compare chunking strategies ---
    print("\n" + "=" * 60)
    print("PART 1: Chunking Strategy Comparison")
    print("=" * 60)

    sample_text = """Sony WH-1000XM5 Premium Wireless Headphones

Industry-leading noise cancellation powered by two processors and eight microphones. The Auto NC Optimizer automatically adjusts to your environment.

Exceptional sound quality with newly designed 30mm drivers. Hi-Res Audio certified for studio-quality listening. DSEE Extreme upscales compressed music in real time.

All-day comfort with ultra-lightweight design at just 250g. Soft-fit leather provides a gentle, pressure-free fit even during extended listening sessions."""

    print("\nFixed-size chunks:")
    fixed_chunks = demo_fixed_chunking(sample_text)
    for i, chunk in enumerate(fixed_chunks):
        print(f"  Chunk {i + 1} ({len(chunk.page_content)} chars): "
              f"{chunk.page_content[:60]}...")

    print("\nRecursive chunks:")
    recursive_chunks = demo_recursive_chunking(sample_text)
    for i, chunk in enumerate(recursive_chunks):
        print(f"  Chunk {i + 1} ({len(chunk.page_content)} chars): "
              f"{chunk.page_content[:60]}...")

    # --- Part 2: E-commerce chunking ---
    print("\n" + "=" * 60)
    print("PART 2: E-Commerce Product Chunking")
    print("=" * 60)

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    with open(os.path.join(data_dir, "products.json")) as f:
        products = json.load(f)

    product_chunks = chunk_product_catalog(products)
    print(f"\n{len(products)} products -> {len(product_chunks)} chunks")
    print(f"  (2 chunks per product: overview + features)")

    # Show example chunks for one product
    # NOTE: video uses "PROD-001"; this data file uses "TG-001"
    sony_chunks = [c for c in product_chunks
                   if c.metadata["product_id"] == "TG-001"]
    for chunk in sony_chunks:
        print(f"\n  [{chunk.metadata['type']}]")
        print(f"  {chunk.page_content[:120]}...")

    # --- Part 3: Full ingestion pipeline ---
    print("\n" + "=" * 60)
    print("PART 3: Full Ingestion Pipeline")
    print("=" * 60)

    # NOTE: reviews.json / faqs.json are sample data created for this project
    with open(os.path.join(data_dir, "reviews.json")) as f:
        reviews = json.load(f)
    with open(os.path.join(data_dir, "faqs.json")) as f:
        faqs = json.load(f)

    pipeline = DocumentIngestionPipeline()
    pipeline.add_products(products)
    pipeline.add_reviews(reviews)
    pipeline.add_faqs(faqs)

    index_path = os.path.join(os.path.dirname(__file__), "techgear_index")
    vector_store = pipeline.build_index(save_path=index_path)

    # --- Part 4: Test retrieval across sources ---
    print("\n" + "=" * 60)
    print("PART 4: Cross-Source Retrieval")
    print("=" * 60)

    test_queries = [
        "best noise canceling headphones",
        "comfortable for long flights",
        "what is the return policy",
        "laptop for software development",
    ]

    for query in test_queries:
        print(f"\nQ: {query}")
        results = vector_store.similarity_search(query, k=2)
        for doc in results:
            source = doc.metadata.get("type", "unknown")
            print(f"  [{source}] {doc.page_content[:80]}...")


    # --- Part 5: Parent-child chunking ---
    # NOTE: added demo (not shown in the clips)
    print("\n" + "=" * 60)
    print("PART 5: Parent-Child Chunking")
    print("=" * 60)

    long_text = "\n\n".join(
        f"{p['name']} ({p['brand']}, ${p['price']})\n{p['description']}\n"
        + "\n".join("- " + f for f in p["features"])
        for p in products
    )
    child_index, parent_store, parents, children = build_parent_child_index(
        long_text, pipeline.embeddings
    )
    print(f"\n  {len(parents)} parent chunks -> {len(children)} child chunks")

    pc_query = "multipoint bluetooth"
    print(f"\nQ: {pc_query}")
    for child, parent in parent_child_search(pc_query, child_index, parent_store):
        print(f"  child  ({len(child.page_content)} chars): {child.page_content[:60]}...")
        print(f"  parent ({len(parent.page_content)} chars): {parent.page_content[:80]}...")


# Expected output (from the video, so far):
# PART 1: Fixed-size chunks: 3 chunks (193 / 165 / 154 chars)
#         Recursive chunks:  3 chunks (194 / 165 / 154 chars)
# PART 2: 8 products -> 16 chunks (2 chunks per product: overview + features)
#   [overview] Product: Sony WH-1000XM5 / Brand: Sony / Price: $349.99 / Category: headphones ...
#   [features] Sony WH-1000XM5 Features: - 30-hour battery life - Adaptive noise cancellation ...
# PART 3: Added 16 product chunks / Added 10 review chunks / Added 8 FAQ chunks
#   Building index from 34 documents... Index saved to '.../techgear_index/'
# PART 4: Q: best noise canceling headphones
#   [overview] Product: Bose QuietComfort Ultra ...
#   [review] Review for Sony WH-1000XM5 Rating: 5/5 | Verified: True ...
