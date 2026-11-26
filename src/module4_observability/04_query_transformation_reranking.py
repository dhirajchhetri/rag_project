"""
Course 2, Module 4 Demo: Query Transformation & Reranking

Demonstrates:
- Query rewriting (fix vague/informal queries)
- Query expansion (multiple variants for coverage)
- HyDE - Hypothetical Document Embedding
- LLM-based reranking
- Full optimization pipeline: rewrite -> expand -> retrieve -> dedupe -> rerank

Requirements: langchain-openai, faiss-cpu, python-dotenv
"""
# NOTE: lines 1-56 (imports, constants, store loader) were not visible in the clips; reconstructed

import os
import json

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS

load_dotenv()

MODEL = "gpt-3.5-turbo"
EMBEDDING_MODEL = "text-embedding-3-small"


# ============================================================
# STEP 1: Load Product Knowledge Base
# ============================================================

def load_product_store() -> FAISS:
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    with open(os.path.join(data_dir, "products.json")) as f:
        products = json.load(f)
    documents = [
        Document(
            page_content=(
                f"Product: {p['name']} | Brand: {p['brand']} | "
                f"Price: ${p['price']} | Category: {p['category']}\n"
                f"{p['description']}\nFeatures: {', '.join(p['features'])}"
            ),
            metadata={"name": p["name"], "price": p["price"]},
        )
        for p in products
    ]
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return FAISS.from_documents(documents, embeddings)


# ============================================================
# STEP 2: Query Rewriting
# ============================================================

def rewrite_query(query: str, context: str = "", llm: ChatOpenAI = None) -> str:
    """Rewrite a vague or informal query into a clear, search-friendly form."""
    if llm is None:
        llm = ChatOpenAI(model=MODEL, temperature=0)

    prompt = ChatPromptTemplate.from_template(
        "You are a query rewriter for an e-commerce product search system.\n"
        "Rewrite the user's query to be clear, specific, and search-friendly.\n\n"
        "Original query: {query}\n"
        "Conversation context: {context}\n\n"
        "Rules:\n"
        "- Fix typos and grammar\n"
        "- Expand abbreviations\n"
        "- Add implicit context from conversation\n"
        "- Keep it concise (under 15 words)\n\n"
        "Rewritten query (return ONLY the rewritten query, no explanation):"
    )
    chain = prompt | llm
    result = chain.invoke({"query": query, "context": context or "None"})
    return result.content.strip()  # NOTE: return line not visible


# ============================================================
# STEP 3: Query Expansion
# ============================================================

def expand_query(query: str, llm: ChatOpenAI = None) -> list[str]:
    """Generate 3 alternative query variants to improve retrieval coverage."""
    if llm is None:
        llm = ChatOpenAI(model=MODEL, temperature=0.3)

    prompt = ChatPromptTemplate.from_template(
        "Generate 3 alternative search queries for the following question.\n"
        "Each query should approach the topic from a different angle.\n\n"
        "Original: {query}\n\n"
        "Return exactly 3 alternatives, one per line, no numbering or bullets:"
    )
    chain = prompt | llm
    result = chain.invoke({"query": query})
    variants = [q.strip() for q in result.content.strip().split("\n") if q.strip()][:3]
    return [query] + variants  # Include original + 3 variants


# ============================================================
# STEP 4: HyDE - Hypothetical Document Embedding
# ============================================================

def hyde_search(query: str, store: FAISS, llm: ChatOpenAI = None, k: int = 3) -> list[Document]:
    """Search using a hypothetical answer instead of the raw query.

    Traditional: Query -> Embed -> Search
    HyDE:        Query -> Generate Answer -> Embed Answer -> Search
    """
    if llm is None:
        llm = ChatOpenAI(model=MODEL, temperature=0.3)

    # Generate a hypothetical product description that would answer the query
    prompt = ChatPromptTemplate.from_template(
        "Write a detailed product description that would answer this question.\n"
        "Write as if describing a real product in a product catalog.\n\n"
        "Question: {query}\n\n"
        "Product description (2-3 sentences):"
    )
    chain = prompt | llm
    hypothetical_doc = chain.invoke({"query": query}).content

    # Search using the hypothetical document (closer to actual product descriptions)
    results = store.similarity_search(hypothetical_doc, k=k)
    return results, hypothetical_doc


# ============================================================
# STEP 5: LLM Reranking
# ============================================================
# NOTE: lines 134-168 not visible; reconstructed (only the final sort line was partly visible)

def rerank_with_scores(query: str, docs: list[Document], llm: ChatOpenAI = None) -> list[tuple]:
    """Score each document's relevance to the query (0-10) with the LLM and sort."""
    if llm is None:
        llm = ChatOpenAI(model=MODEL, temperature=0)

    prompt = ChatPromptTemplate.from_template(
        "Rate how relevant this product is to the search query on a scale of 0-10.\n\n"
        "Query: {query}\n\nProduct: {doc}\n\n"
        "Return ONLY a number:"
    )
    chain = prompt | llm

    scored = []
    for doc in docs:
        try:
            score = float(chain.invoke({"query": query, "doc": doc.page_content[:500]}).content.strip())
        except ValueError:
            score = 0.0
        scored.append((doc, score))
    return sorted(scored, key=lambda x: x[1], reverse=True)


# ============================================================
# STEP 6: Full Optimization Pipeline
# ============================================================

def optimized_retrieve(query: str, store: FAISS, llm: ChatOpenAI, context: str = "") -> list[Document]:
    """Full pipeline: rewrite -> expand -> retrieve -> deduplicate -> rerank."""
    # Stage 1: Rewrite
    rewritten = rewrite_query(query, context, llm)

    # Stage 2: Expand
    variants = expand_query(rewritten, llm)

    # Stage 3: Retrieve from all variants
    all_docs = []
    for variant in variants:
        docs = store.similarity_search(variant, k=5)
        all_docs.extend(docs)

    # Stage 4: Deduplicate by content hash
    seen = set()
    unique_docs = []
    for doc in all_docs:
        doc_hash = hash(doc.page_content)
        if doc_hash not in seen:
            seen.add(doc_hash)
            unique_docs.append(doc)

    # Stage 5: Rerank top candidates
    if len(unique_docs) > 3:
        scored = rerank_with_scores(query, unique_docs[:8], llm)
        return [doc for doc, _ in scored[:4]]

    return unique_docs[:4]


# ============================================================
# DEMO EXECUTION
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("QUERY TRANSFORMATION & RERANKING - TechGear Shop")
    print("=" * 60)

    print("\n  Loading product knowledge base...")
    store = load_product_store()
    llm = ChatOpenAI(model=MODEL, temperature=0)
    print("  Ready")

    # --- Demo 1: Query Rewriting ---
    # NOTE: test cases reconstructed from the terminal output
    print("\n" + "=" * 60)
    print("PART 1: Query Rewriting")
    print("=" * 60)
    rewrite_cases = [
        ("sony thing with noise stuff", ""),
        ("cheaper one", "User was looking at Sony WH-1000XM5 ($349)"),
        ("headphones 4 gym under 200 bucks", ""),
    ]
    for query, context in rewrite_cases:
        rewritten = rewrite_query(query, context, llm)
        print(f"\n  Original : {query}")
        if context:
            print(f"  Context  : {context}")
        print(f"  Rewritten: {rewritten}")

    # --- Demo 2: Query Expansion ---
    print("\n" + "=" * 60)
    print("PART 2: Query Expansion")
    print("=" * 60)

    original_query = "best headphones for airplane travel"
    variants = expand_query(original_query, llm)

    print(f"\n  Original: {original_query}")
    print(f"  Variants ({len(variants)} total):")
    for i, v in enumerate(variants):
        label = "(original)" if i == 0 else f"(variant {i})"
        print(f"    {i+1}. {v} {label}")

    # Retrieve from all variants
    all_docs = []
    for v in variants:
        docs = store.similarity_search(v, k=3)
        all_docs.extend(docs)

    # Deduplicate
    seen = set()
    unique = [d for d in all_docs if not (d.page_content in seen or seen.add(d.page_content))]  # NOTE: not visible
    print(f"\n  Retrieved {len(all_docs)} total docs -> {len(unique)} unique after dedup")

    # --- Demo 3: HyDE ---
    # NOTE: start of this section not visible; reconstructed from the output
    print("\n" + "=" * 60)
    print("PART 3: HyDE - Hypothetical Document Embedding")
    print("=" * 60)

    hyde_query = "headphones good for working out"
    hyde_results, hypothetical_doc = hyde_search(hyde_query, store, k=3)
    direct_results = store.similarity_search(hyde_query, k=3)

    print(f"\n  Query: {hyde_query}")
    print(f"\n  Hypothetical doc generated:\n    \"{hypothetical_doc[:200]}...\"")
    print("\n  Top result via HyDE:")
    if hyde_results:
        print(f"    {hyde_results[0].page_content[:150]}...")
    print("\n  Direct search top result:")
    if direct_results:
        print(f"    {direct_results[0].page_content[:150]}...")

    # --- Demo 4: Full Optimized Pipeline ---
    print("\n" + "=" * 60)
    print("PART 4: Full Optimization Pipeline")
    print("=" * 60)
    print("  Pipeline: rewrite -> expand -> retrieve -> deduplicate -> rerank")

    test_query = "good headphones for planes under 400"
    print(f"\n  Query: {test_query}")

    final_docs = optimized_retrieve(test_query, store, llm)

    print(f"\n  Top {len(final_docs)} results after full pipeline:")
    for i, doc in enumerate(final_docs, 1):
        name = doc.metadata.get("name", "Unknown")
        price = doc.metadata.get("price", "?")
        print(f"    {i}. {name} (${price})")

    print("\n" + "=" * 60)
    print("Pipeline summary:")
    print("  Query -> Rewrite -> Expand (4 variants) -> Retrieve -> Dedupe -> Rerank -> Top 4")
    print("=" * 60)
    print("Demo complete.")
