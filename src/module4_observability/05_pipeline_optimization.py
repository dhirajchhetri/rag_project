"""
Course 2, Module 4 Demo: Pipeline Optimization Case Study

Scenario: TechGear Shop chatbot is slow and giving irrelevant results.
Goal: Reduce latency, improve relevance, cut costs.

Demonstrates:
- LangSmith live tracing setup
- Baseline vs optimized RAG pipeline (chunking, k)
- Query transformation
- Smart model routing
- Semantic cache
- Before/after results dashboard

Requirements: langchain, langchain-openai, langchain-text-splitters, faiss-cpu, python-dotenv
"""
# NOTE: lines 1-40 (imports, constants) were not visible in the clips; reconstructed

import os
import json
import time
import hashlib

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

MODEL_FAST = "gpt-3.5-turbo"
MODEL_QUALITY = "gpt-4o"  # NOTE: not visible; set to the course's quality model
EMBEDDING_MODEL = "text-embedding-3-small"


# ============================================================
# STEP 0: LangSmith Live Tracing Setup
# ============================================================

def setup_langsmith_tracing() -> bool:
    """Enable LangSmith tracing - all LangChain runs are traced automatically.

    Requires in .env:
        LANGCHAIN_TRACING_V2=true
        LANGCHAIN_API_KEY=lsv2_pt_...
        LANGCHAIN_PROJECT=course2-rag-workflows
    """
    tracing_enabled = os.environ.get("LANGCHAIN_TRACING_V2", "false").lower() == "true"
    api_key_set = bool(os.environ.get("LANGCHAIN_API_KEY"))
    project = os.environ.get("LANGCHAIN_PROJECT", "default")

    print(f"  LangSmith tracing : {'ENABLED' if tracing_enabled else 'DISABLED'}")
    print(f"  API key set       : {api_key_set}")
    print(f"  Project           : {project}")

    if tracing_enabled and api_key_set:
        print("\n  Live traces -> https://smith.langchain.com")
        print("     Open the dashboard now - runs will appear in real time.")
    else:
        print("\n  To enable: set LANGCHAIN_TRACING_V2=true and LANGCHAIN_API_KEY in .env")

    return tracing_enabled and api_key_set


# ============================================================
# STEP 1: Load Documents
# ============================================================
# NOTE: lines 70-97 not visible; reconstructed

def load_documents() -> list[Document]:
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    with open(os.path.join(data_dir, "products.json")) as f:
        products = json.load(f)
    return [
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


# ============================================================
# STEP 2: Baseline Pipeline (before optimization)
# ============================================================

def build_baseline_pipeline(documents: list[Document]) -> tuple:
    """Build the original unoptimized pipeline."""
    # Large chunks - the "before" state
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    store = FAISS.from_documents(chunks, embeddings)
    retriever = store.as_retriever(search_kwargs={"k": 5})

    llm = ChatOpenAI(model=MODEL_FAST, temperature=0)
    prompt = ChatPromptTemplate.from_template(
        "Answer the question based on the context.\n\nContext:\n{context}\n\nQuestion: {question}"
    )
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, len(chunks)


# ============================================================
# STEP 3: Optimized Pipeline
# ============================================================

def build_optimized_pipeline(documents: list[Document]) -> tuple:
    """Build the optimized pipeline with all improvements applied."""
    # Optimization 1: Smaller, focused chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=30,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(documents)

    # Optimization 2: Better embedding model (already using 3-small)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    store = FAISS.from_documents(chunks, embeddings)
    retriever = store.as_retriever(search_kwargs={"k": 3})  # Fewer, better chunks

    llm = ChatOpenAI(model=MODEL_FAST, temperature=0)
    prompt = ChatPromptTemplate.from_template(
        "Answer the question based on the context.\n\nContext:\n{context}\n\nQuestion: {question}"
    )
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, store, len(chunks)


# ============================================================
# STEP 4: Smart Model Routing
# ============================================================

def route_to_model(query: str) -> str:
    """Route simple queries to fast model, complex to quality model."""
    simple_patterns = [
        "price of", "how much", "what is the price",
        "is it in stock", "do you have",
    ]
    is_simple = any(p in query.lower() for p in simple_patterns)
    return MODEL_FAST if is_simple else MODEL_QUALITY


# ============================================================
# STEP 5: Semantic Cache
# ============================================================

class SemanticCache:
    """Cache responses for repeated or near-identical queries."""

    def __init__(self):
        self._cache: dict[str, str] = {}
        self.hits = 0
        self.misses = 0

    def _key(self, query: str) -> str:
        # Simple exact-match cache for demo; production uses embedding similarity
        return hashlib.md5(query.lower().strip().encode()).hexdigest()

    def get(self, query: str) -> str | None:
        key = self._key(query)
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        return None

    # NOTE: everything below in this class was not visible; reconstructed
    def set(self, query: str, response: str):
        self._cache[self._key(query)] = response

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


# ============================================================
# STEP 6: Benchmark Helper
# ============================================================
# NOTE: not visible; reconstructed from the terminal output

def benchmark(chain, queries: list[str], label: str, cache: SemanticCache = None) -> dict:
    print(f"\n  Running {label}...")
    latencies = []
    for q in queries:
        if cache is not None:
            cached = cache.get(q)
            if cached is not None:
                print(f"    [CACHE HIT] {q[:40]}...")
                continue
        start = time.time()
        response = chain.invoke(q)
        elapsed = time.time() - start
        latencies.append(elapsed)
        if cache is not None:
            cache.set(q, response)
        print(f"    [{elapsed:.2f}s] {q[:40]}...")
    avg = sum(latencies) / len(latencies) if latencies else 0.0
    return {"avg_latency": avg, "latencies": latencies}


# ============================================================
# DEMO EXECUTION
# ============================================================
# NOTE: only lines ~301-331 of main were visible; the rest is reconstructed from the terminal output

if __name__ == "__main__":
    print("=" * 60)
    print("PIPELINE OPTIMIZATION CASE STUDY - TechGear Shop")
    print("=" * 60)
    print("\n  Scenario: TechGear Shop chatbot is slow and giving irrelevant results.")
    print("  Goal: Reduce latency, improve relevance, cut costs.")

    print("\n" + "=" * 60)
    print("LANGSMITH TRACING")
    print("=" * 60)
    setup_langsmith_tracing()

    documents = load_documents()
    test_queries = [
        "What are the best noise-canceling headphones?",
        "Compare Sony and Bose headphones",
        "Show me wireless earbuds for the gym",
        "What are the best noise-canceling headphones?",  # repeat -> cache hit
    ]

    # --- Baseline ---
    print("\n" + "=" * 60)
    print("BASELINE PIPELINE (before optimization)")
    print("=" * 60)
    print("  Config: chunk_size=1000, k=5, no cache")
    baseline_chain, baseline_chunks = build_baseline_pipeline(documents)
    print(f"  Index: {baseline_chunks} chunks")
    baseline_results = benchmark(baseline_chain, test_queries, "Baseline")

    # --- Optimized ---
    print("\n" + "=" * 60)
    print("OPTIMIZED PIPELINE (all improvements applied)")
    print("=" * 60)
    print("  Config: chunk_size=300, k=3, semantic cache, smart routing")

    optimized_chain, opt_store, opt_chunks = build_optimized_pipeline(documents)
    cache = SemanticCache()
    print(f"  Index: {opt_chunks} chunks (smaller, more focused)")

    optimized_results = benchmark(optimized_chain, test_queries, "Optimized", cache)

    # --- Optimization 3: Query Transformation Demo ---
    print("\n" + "=" * 60)
    print("OPTIMIZATION 3: Query Transformation")
    print("=" * 60)

    llm = ChatOpenAI(model=MODEL_FAST, temperature=0)
    rewrite_prompt = ChatPromptTemplate.from_template(
        "Rewrite this query to be clear and search-friendly (return only the rewritten query):\n{query}"
    )
    rewrite_chain = rewrite_prompt | llm | StrOutputParser()

    messy_queries = [
        "sony thing with noise stuff",
        "headphones 4 gym under 200 bucks",
    ]
    for q in messy_queries:
        rewritten = rewrite_chain.invoke({"query": q})
        print(f"\n  Before: {q}")
        print(f"  After : {rewritten}")

    # --- Optimization 4: Smart Model Routing ---
    print("\n" + "=" * 60)
    print("OPTIMIZATION 4: Smart Model Routing")
    print("=" * 60)
    routing_queries = [
        "What is the price of Sony WH-1000XM5?",
        "Compare the noise cancellation technology across all products",
        "Is the MacBook Pro in stock?",
        "Explain the difference between active and passive noise cancellation",
    ]
    for q in routing_queries:
        model = route_to_model(q)
        tier = "simple" if model == MODEL_FAST else "complex"
        print(f"  [{tier:<7}] -> {model:<15} | {q}")

    # --- Optimization 5: Semantic Cache Results ---
    print("\n" + "=" * 60)
    print("OPTIMIZATION 5: Semantic Cache Results")
    print("=" * 60)
    print(f"  Cache hits  : {cache.hits}")
    print(f"  Cache misses: {cache.misses}")
    print(f"  Hit rate    : {cache.hit_rate:.0%}")
    print(f"  Cached queries get ~0.00s response vs ~{optimized_results['avg_latency']:.1f}s average")

    # --- Results Dashboard ---
    print("\n" + "=" * 60)
    print("RESULTS DASHBOARD - Before vs After")
    print("=" * 60)
    b, o = baseline_results["avg_latency"], optimized_results["avg_latency"]
    change = f"{(o - b) / b:+.0%}" if b else "n/a"
    print(f"\n  {'Metric':<16}{'Before':>10}{'After':>10}{'Change':>10}")
    print(f"  {'-' * 14:<16}{'-' * 8:>10}{'-' * 8:>10}{'-' * 8:>10}")
    print(f"  {'Avg Latency':<16}{b:>9.2f}s{o:>9.2f}s{change:>10}")
    chunk_change = f"{(opt_chunks - baseline_chunks) / baseline_chunks:+.0%}" if baseline_chunks else "n/a"
    print(f"  {'Index Chunks':<16}{baseline_chunks:>10}{opt_chunks:>10}{chunk_change:>10}")
    print(f"  {'Cache Hit Rate':<16}{'N/A':>10}{cache.hit_rate:>10.0%}{'new':>10}")

    print("\n  Optimization priority (highest impact first):")
    print("    1. Chunking strategy    -> better retrieval precision")
    print("    2. Query transformation -> better recall")
    print("    3. Semantic caching     -> lower latency and cost")
    print("    4. Model routing        -> lower cost on simple queries")

    print("\n" + "=" * 60)
    print("Demo complete.")
