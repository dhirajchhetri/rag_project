"""
Course 2, Module 3 Demo: Multi-Step Retrieval Agents

Demonstrates:
- Planning a query into 2-4 action steps
- Dynamic step execution routed to product / review retrievers
- Analysis steps that synthesize earlier results
- Final answer synthesis and conditional looping in LangGraph

Requirements: langgraph, langchain-openai, faiss-cpu, python-dotenv
"""
# NOTE: header docstring and imports were not visible in the clips; reconstructed from usage

import os
import json

from dotenv import load_dotenv
from typing import TypedDict

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, END

load_dotenv()

MODEL = "gpt-3.5-turbo"
EMBEDDING_MODEL = "text-embedding-3-small"


# ============================================================
# Shared: Load Product & Review Retrievers
# ============================================================

def load_retrievers():
    """Build separate retrievers for products and reviews."""
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    # Product retriever
    with open(os.path.join(data_dir, "products.json")) as f:
        products = json.load(f)
    product_docs = [
        Document(
            page_content=(
                f"Product: {p['name']} | Brand: {p['brand']} | "
                f"Price: ${p['price']} | Category: {p['category']}\n"
                f"{p['description']}\nFeatures: {', '.join(p['features'])}"
            ),
            metadata=p,
        )
        for p in products
    ]
    product_store = FAISS.from_documents(product_docs, embeddings)

    # Review retriever
    with open(os.path.join(data_dir, "reviews.json")) as f:
        reviews = json.load(f)
    review_docs = [
        Document(
            page_content=(
                f"Review for {r['product_name']}: {r['rating']}/5\n{r['content']}"
            ),
            metadata={"product": r["product_name"], "rating": r["rating"]},
        )
        for r in reviews
    ]
    review_store = FAISS.from_documents(review_docs, embeddings)

    return (
        product_store.as_retriever(search_kwargs={"k": 3}),
        review_store.as_retriever(search_kwargs={"k": 3}),  # NOTE: line not visible; assumed same k
    )


# ============================================================
# STEP 1: Define Multi-Step State
# ============================================================

class MultiStepState(TypedDict):
    query: str
    plan: list
    current_step: int
    intermediate_results: list
    needs_more_info: bool
    final_answer: str


# ============================================================
# STEP 2: Plan Creation
# ============================================================

def create_plan(state: MultiStepState) -> MultiStepState:
    """Create an execution plan based on the user query."""
    prompt = f"""Create a step-by-step plan to answer this query:
"{state['query']}"

Return a JSON array of 2-4 short action steps. Each step should start
with a verb like "Search", "Retrieve", "Analyze", or "Compare".

Return JSON array only:"""

    try:
        response = llm.invoke(prompt)
        plan = json.loads(response.content)
    except (json.JSONDecodeError, KeyError):
        plan = [f"Search for information about: {state['query']}"]

    return {"plan": plan, "current_step": 0, "intermediate_results": []}


# ============================================================
# STEP 3: Dynamic Step Execution
# ============================================================

def execute_step(state: MultiStepState) -> MultiStepState:
    """Execute the current step, routing to the appropriate retriever."""
    step = state["plan"][state["current_step"]]
    step_lower = step.lower()

    try:
        # Route to appropriate retriever based on step description
        if "review" in step_lower or "rating" in step_lower:
            docs = review_retriever.invoke(state["query"])
            result = {
                "step": step,
                "source": "reviews",
                "documents": [doc.page_content for doc in docs],
            }
        elif "compare" in step_lower or "analyze" in step_lower:
            # Analysis step - synthesize from previous results
            context = "\n".join(
                doc
                for r in state["intermediate_results"]
                for doc in r.get("documents", [])
            )
            analysis_prompt = f"""Perform this analysis: {step}

Available information:
{context[:2000]}

Original query: {state['query']}

Provide your analysis."""

            try:
                analysis = llm.invoke(analysis_prompt).content
            except Exception as e:
                analysis = f"Analysis failed: {e}"
            result = {"step": step, "source": "analysis", "analysis": analysis}
        else:
            # Default: product search
            docs = product_retriever.invoke(state["query"])
            result = {
                "step": step,
                "source": "products",
                "documents": [doc.page_content for doc in docs],
            }

    except Exception as e:
        # Graceful fallback on error
        result = {"step": step, "error": str(e), "skipped": True}

    return {
        "intermediate_results": state["intermediate_results"] + [result],
        "current_step": state["current_step"] + 1,
    }


# ============================================================
# STEP 4: Synthesis and Routing
# ============================================================

def synthesize_answer(state: MultiStepState) -> MultiStepState:
    """Combine all intermediate results into a final answer."""
    results_text = []
    for r in state["intermediate_results"]:
        if r.get("skipped"):
            results_text.append(f"Step '{r['step']}': Skipped due to error")
        elif "analysis" in r:
            results_text.append(f"Step '{r['step']}':\n{r['analysis'][:500]}")
        elif "documents" in r:
            docs_preview = "\n".join(r["documents"][:2])
            results_text.append(f"Step '{r['step']}' ({r['source']}):\n{docs_preview[:500]}")

    prompt = f"""Based on the following research, provide a comprehensive answer.

Original Query: {state['query']}

Research Results:
{chr(10).join(results_text)}

Provide a helpful, complete response."""

    try:
        response = llm.invoke(prompt)
        final_answer = response.content
    except Exception as e:
        final_answer = f"Failed to synthesize answer: {e}"
    return {"final_answer": final_answer}


def should_continue(state: MultiStepState) -> str:
    """Determine if more steps are needed."""
    if state["current_step"] >= len(state["plan"]):
        return "synthesize"
    return "execute"


# ============================================================
# STEP 5: Build the Multi-Step Agent Graph
# ============================================================

def build_multi_step_agent():
    # NOTE: body not visible in the clips; reconstructed from the nodes above
    graph = StateGraph(MultiStepState)
    graph.add_node("plan", create_plan)
    graph.add_node("execute", execute_step)
    graph.add_node("synthesize", synthesize_answer)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "execute")
    graph.add_conditional_edges(
        "execute",
        should_continue,
        {"execute": "execute", "synthesize": "synthesize"},
    )
    graph.add_edge("synthesize", END)
    return graph.compile()


# ============================================================
# DEMO EXECUTION
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("MULTI-STEP RETRIEVAL AGENTS - TechGear Shop")
    print("=" * 60)

    # Initialize globals
    product_retriever, review_retriever = load_retrievers()
    llm = ChatOpenAI(model=MODEL, temperature=0)

    agent = build_multi_step_agent()

    test_queries = [
        "Compare Sony WH-1000XM5 and Bose QC Ultra. Which has better reviews for commuting?",
        "Find the best earbuds under $250 and check their customer ratings",
    ]

    for query in test_queries:
        print(f"\n{'=' * 60}")
        print(f"Query: {query}")
        print("-" * 60)
        # NOTE: rest of loop not visible; reconstructed from the terminal output
        result = agent.invoke({
            "query": query,
            "plan": [],
            "current_step": 0,
            "intermediate_results": [],
            "needs_more_info": False,
            "final_answer": "",
        })

        print("\n  Execution Plan:")
        for i, step in enumerate(result["plan"], 1):
            print(f"    {i}. {step}")
        print(f"\n  Steps executed: {len(result['intermediate_results'])}")
        print(f"\n  Final Answer:\n  {result['final_answer'][:800]}...")
