"""
Course 2, Module 4 Demo: LangFuse as an Open-Source Alternative to LangSmith

Demonstrates:
- LangFuse setup check (cloud or self-hosted)
- Integration via LangChain CallbackHandler
- Integration via @observe decorator (nested spans)
- Recording user feedback scores
- LangSmith vs LangFuse comparison

Requirements: langfuse, langchain-openai, faiss-cpu, python-dotenv
"""
# NOTE: lines 1-22 (docstring + first imports) were not visible in the clips; reconstructed

import os
import json

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import time

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS

load_dotenv()

MODEL = "gpt-3.5-turbo"
EMBEDDING_MODEL = "text-embedding-3-small"


# ============================================================
# STEP 1: LangFuse Setup Check
# ============================================================

def setup_langfuse() -> bool:
    """Check LangFuse configuration and show setup instructions."""
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
    host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")

    configured = bool(public_key and secret_key)

    print(f"  Public key set : {bool(public_key)}")
    print(f"  Secret key set : {bool(secret_key)}")
    print(f"  Host           : {host}")

    if not configured:
        print("\n  To enable live tracing, add to your .env:")
        print("    LANGFUSE_PUBLIC_KEY=pk-lf-...")
        print("    LANGFUSE_SECRET_KEY=sk-lf-...")
        print("    LANGFUSE_HOST=https://cloud.langfuse.com")
        print("\n  Self-hosted option:")
        print("    git clone https://github.com/langfuse/langfuse.git")
        print("    cd langfuse && docker compose up -d")
        print("\n  Running in simulation mode - code structure is identical.")

    return configured


# ============================================================
# STEP 2: Build Product Knowledge Base (shared with Module 3)
# ============================================================
# NOTE: body not visible in the clips; reconstructed (same format as module 3)

def build_product_store() -> FAISS:
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    with open(os.path.join(data_dir, "products.json")) as f:
        products = json.load(f)
    docs = [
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
    return FAISS.from_documents(docs, OpenAIEmbeddings(model=EMBEDDING_MODEL))


def build_chain(store: FAISS):
    # NOTE: not visible; reconstructed as the same LCEL RAG chain used in 02_langsmith_tracing.py
    retriever = store.as_retriever(search_kwargs={"k": 3})
    prompt = ChatPromptTemplate.from_template(
        "Answer the question based on the context below.\n\n"
        "Context:\n{context}\n\nQuestion: {question}"
    )
    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | ChatOpenAI(model=MODEL, temperature=0)
        | StrOutputParser()
    )


# ============================================================
# STEP 3: Integration via CallbackHandler
# ============================================================

def demo_callback_handler(store: FAISS):
    chain = build_chain(store)  # NOTE: start of function not visible
    try:
        from langfuse.callback import CallbackHandler

        handler = CallbackHandler(
            public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", ""),
            secret_key=os.environ.get("LANGFUSE_SECRET_KEY", ""),
            host=os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        )

        print("  Using LangFuse CallbackHandler (live tracing)")
        result = chain.invoke(
            "What are the best headphones for commuting?",
            config={"callbacks": [handler]},
        )
    except (ImportError, Exception):
        print("  LangFuse not configured - running without callback")
        result = chain.invoke("What are the best headphones for commuting?")

    return result


# ============================================================
# STEP 4: Integration via @observe Decorator
# ============================================================

try:
    from langfuse.decorators import observe, langfuse_context

    @observe()
    def retrieve_documents(query: str, store: FAISS) -> list[str]:
        """Traced retrieval step."""
        docs = store.similarity_search(query, k=3)
        return [doc.page_content for doc in docs]

    @observe(as_type="generation")
    def generate_response(query: str, context: str) -> str:
        """Traced generation step with metadata."""
        langfuse_context.update_current_observation(
            metadata={"query_type": "product_search"},
            tags=["production", "v1"],
        )
        llm = ChatOpenAI(model=MODEL, temperature=0)
        prompt = f"Context:\n{context}\n\nQuestion: {query}"
        response = llm.invoke(prompt)
        return response.content

    @observe()
    def full_rag_pipeline(query: str, store: FAISS) -> str:
        """Full pipeline - each nested @observe creates a child span."""
        docs = retrieve_documents(query, store)
        context = "\n\n".join(docs[:2])
        return generate_response(query, context)

except ImportError:
    # Fallback when langfuse not installed
    def retrieve_documents(query: str, store: FAISS) -> list[str]:
        docs = store.similarity_search(query, k=3)
        return [doc.page_content for doc in docs]

    # NOTE: rest of fallback not visible; mirrors the traced versions
    def generate_response(query: str, context: str) -> str:
        llm = ChatOpenAI(model=MODEL, temperature=0)
        return llm.invoke(f"Context:\n{context}\n\nQuestion: {query}").content

    def full_rag_pipeline(query: str, store: FAISS) -> str:
        docs = retrieve_documents(query, store)
        return generate_response(query, "\n\n".join(docs[:2]))


# ============================================================
# STEP 5: Recording User Feedback
# ============================================================
def demo_user_feedback():
    print("  (Attach thumbs up/down scores to traces for quality tracking)")
    try:
        # NOTE: lines 189-199 not visible; client creation reconstructed
        from langfuse import Langfuse

        langfuse = Langfuse(
            public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
            secret_key=os.environ["LANGFUSE_SECRET_KEY"],
            host=os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        )

        # Create a trace
        trace = langfuse.trace(
            name="product_chat",
            user_id="user_alice",
            metadata={"source": "web_app", "session": "sess_001"},
        )

        # Simulate: user clicks thumbs up
        langfuse.score(
            trace_id=trace.id,
            name="user_feedback",
            value=1,
            comment="Great recommendation!",
        )

        print(f"  Trace ID: {trace.id}")
        print("  Feedback recorded: thumbs up (score=1)")

    except (ImportError, Exception) as e:
        # Simulate the pattern without live connection
        simulated_trace_id = "trace_sim_001"
        print(f"  Simulated trace ID: {simulated_trace_id}")
        print("  Feedback pattern: langfuse.score(trace_id, name='user_feedback', value=1)")
        print(f"  (Live recording requires LANGFUSE keys - {type(e).__name__})")


# ============================================================
# DEMO EXECUTION
# ============================================================
# NOTE: not visible; reconstructed from the terminal output

if __name__ == "__main__":
    print("=" * 60)
    print("LANGFUSE ALTERNATIVE - TechGear Shop")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("PART 1: LangFuse Configuration")
    print("=" * 60)
    setup_langfuse()

    print("\n  Loading product knowledge base...")
    store = build_product_store()
    print("  Product store ready")

    print("\n" + "=" * 60)
    print("PART 2: Integration via CallbackHandler")
    print("=" * 60)
    print("  (Pass handler to any LangChain chain via config={'callbacks': [handler]})")
    response = demo_callback_handler(store)
    print(f"\n  Response: {response[:200]}...")

    print("\n" + "=" * 60)
    print("PART 3: Integration via @observe Decorator")
    print("=" * 60)
    print("  (Each @observe function becomes a span - nested calls create child spans)")
    for q in ["What wireless earbuds are good for the gym?", "Compare Sony and Samsung earbuds"]:
        print(f"\n  Query: {q}")
        print(f"  Response: {full_rag_pipeline(q, store)[:200]}...")

    print("\n" + "=" * 60)
    print("PART 4: Recording User Feedback")
    print("=" * 60)
    demo_user_feedback()

    print("\n" + "=" * 60)
    print("PART 5: LangSmith vs LangFuse - When to Choose")
    print("=" * 60)
    rows = [
        ("Feature", "LangSmith", "LangFuse"),
        ("-" * 14, "-" * 20, "-" * 20),
        ("Hosting", "Cloud only", "Cloud + Self-hosted"),
        ("Open Source", "No", "Yes (GitHub)"),
        ("LangChain native", "Yes (zero config)", "Via SDK/callback"),
        ("Free tier", "5K traces/month", "Unlimited (self-hosted)"),
        ("Best for", "LangChain/LangGraph", "Privacy/self-hosted"),
    ]
    for a, b, c in rows:
        print(f"  {a:<18}{b:<24}{c}")

    print("\n" + "=" * 60)
    print("Demo complete.")
