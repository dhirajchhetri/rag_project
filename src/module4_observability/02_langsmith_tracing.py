"""
Course 2, Module 4 Demo: LangSmith Setup & Tracing

Demonstrates:
- Configuring LangSmith tracing via environment variables
- Tracing a RAG pipeline (retrieval, prompt, LLM as spans)
- Tracing a LangGraph ReAct agent (thoughts, tool calls, observations)
- Custom metadata with @traceable

Requirements: langchain, langchain-openai, langgraph, langsmith, faiss-cpu, python-dotenv
"""
# NOTE: lines 1-34 (docstring + most imports) were not visible in the clips; reconstructed from usage

import os
import json

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
# Course uses `from langchain.agents import create_agent` (langchain>=1.0).
# Swapped for langgraph's prebuilt ReAct agent to match langgraph==0.2.39 in requirements.txt
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain.tools import tool

load_dotenv()

MODEL = "gpt-3.5-turbo"
EMBEDDING_MODEL = "text-embedding-3-small"


# ============================================================
# STEP 1: LangSmith Setup
# ============================================================

def setup_langsmith():
    """Configure LangSmith tracing via environment variables."""
    # These three variables are all you need
    # Set them in your .env file:
    #   LANGCHAIN_TRACING_V2=true
    #   LANGCHAIN_API_KEY=ls__your_key_here
    #   LANGCHAIN_PROJECT=techgear-chatbot

    tracing_enabled = os.environ.get("LANGCHAIN_TRACING_V2", "false").lower() == "true"
    api_key_set = bool(os.environ.get("LANGCHAIN_API_KEY"))
    project = os.environ.get("LANGCHAIN_PROJECT", "default")

    # NOTE: rest of this function not visible; reconstructed from the terminal output
    print(f"  Tracing enabled : {tracing_enabled}")
    print(f"  API key set     : {api_key_set}")
    print(f"  Project         : {project}")

    if not (tracing_enabled and api_key_set):
        print("\n  To enable live tracing, add to your .env:")
        print("    LANGCHAIN_TRACING_V2=true")
        print("    LANGCHAIN_API_KEY=ls__your_key_here")
        print("    LANGCHAIN_PROJECT=techgear-chatbot")
        print("\n  Running in local mode - all code works, traces won't appear in dashboard.")

    return tracing_enabled and api_key_set


# ============================================================
# STEP 2: Load Product Knowledge Base
# ============================================================
# NOTE: not visible in the clips; reconstructed (same product format as module 3)

def load_product_store() -> FAISS:
    """Load products.json into a FAISS store."""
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


# ============================================================
# STEP 3: Traced RAG Chain
# ============================================================

def build_rag_chain(store: FAISS):
    """Build a RAG chain - LangSmith traces every step automatically."""
    retriever = store.as_retriever(search_kwargs={"k": 3})
    llm = ChatOpenAI(model=MODEL, temperature=0)

    prompt = ChatPromptTemplate.from_template(
        "Answer the question based on the context below.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}"
    )

    # LCEL chain - each step appears as a span in LangSmith
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


# ============================================================
# STEP 4: Traced LangGraph Agent
# ============================================================

def build_traced_agent(store: FAISS):
    """Build a LangGraph agent - LangSmith traces the full ReAct loop."""

    @tool
    def search_products(query: str) -> str:
        """Search TechGear Shop product catalog."""
        docs = store.similarity_search(query, k=3)
        return "\n\n".join(doc.page_content for doc in docs)

    @tool
    def check_inventory(product_name: str) -> str:
        """Check if a product is in stock."""
        inventory = {
            "Sony WH-1000XM5": "In stock (15 units)",
            "Bose QuietComfort Ultra": "In stock (8 units)",
            "Apple AirPods Pro 2": "Out of stock - restock in 2 weeks",
        }
        for name, status in inventory.items():
            if product_name.lower() in name.lower():
                return f"{name}: {status}"
        return f"'{product_name}' not found in inventory."

    llm = ChatOpenAI(model=MODEL, temperature=0)
    checkpointer = MemorySaver()

    return create_react_agent(
        llm,
        [search_products, check_inventory],
        state_modifier=(
            "You are a helpful product assistant for TechGear Shop. "
            "Use tools to find accurate product information."
        ),
        checkpointer=checkpointer,
    )


# ============================================================
# STEP 5: Custom Metadata with @traceable
# ============================================================

try:
    from langsmith import traceable

    @traceable(
        name="product_search_with_metadata",
        metadata={"version": "1.0", "team": "search"},
    )
    def search_with_metadata(query: str, user_id: str, store: FAISS) -> list[str]:
        """Custom traced function - adds user_id and version to the trace."""
        docs = store.similarity_search(query, k=3)
        return [doc.page_content[:100] for doc in docs]

except ImportError:
    def search_with_metadata(query: str, user_id: str, store: FAISS) -> list[str]:
        """Fallback when langsmith not installed."""
        docs = store.similarity_search(query, k=3)
        return [doc.page_content[:100] for doc in docs]


# ============================================================
# DEMO EXECUTION
# ============================================================
# NOTE: not visible in the clips; reconstructed from the terminal output

if __name__ == "__main__":
    print("=" * 60)
    print("LANGSMITH SETUP & TRACING - TechGear Shop")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("PART 1: LangSmith Configuration")
    print("=" * 60)
    tracing_on = setup_langsmith()

    print("\n  Loading product knowledge base...")
    store = load_product_store()
    print("  Product store ready")

    print("\n" + "=" * 60)
    print("PART 2: Tracing a RAG Pipeline")
    print("=" * 60)
    print("  (Each step - retrieval, prompt, LLM - appears as a span in LangSmith)")
    chain = build_rag_chain(store)
    for q in [
        "What are the best noise-canceling headphones under $400?",
        "Compare Sony and Bose headphones",
    ]:
        print(f"\n  Query: {q}")
        print(f"  Answer: {chain.invoke(q)[:200]}...")

    print("\n" + "=" * 60)
    print("PART 3: Tracing a LangGraph Agent")
    print("=" * 60)
    print("  (Full ReAct loop - thoughts, tool calls, observations - all traced)")
    agent = build_traced_agent(store)
    config = {"configurable": {"thread_id": "tracing_demo"}}
    for q in ["Find wireless earbuds under $200", "Is the Sony WH-1000XM5 in stock?"]:
        result = agent.invoke({"messages": [{"role": "user", "content": q}]}, config=config)
        print(f"\n  Query: {q}")
        print(f"  Answer: {result['messages'][-1].content[:200]}...")

    print("\n" + "=" * 60)
    print("PART 4: Custom Metadata with @traceable")
    print("=" * 60)
    print("  (Adds user_id, version, team to each trace for filtering)")
    results = search_with_metadata("noise cancelling headphones", "user_alice", store)
    print(f"\n  Found {len(results)} results for user_alice")
    for r in results:
        print(f"    - {r}...")

    print("\n" + "=" * 60)
    if not tracing_on:
        print("Add LANGCHAIN_API_KEY to .env to see traces in LangSmith dashboard")
    print("=" * 60)
    print("Demo complete.")
