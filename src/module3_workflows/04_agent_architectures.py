"""
Course 2, Module 3 Demo: LangGraph Agent Architectures
Video: C2M3_05 - LangGraph Agent Architectures

Demonstrates:
- ReAct agent with LangGraph prebuilt tools
- Plan-and-Execute agent pattern
- Supervisor agent coordinating specialized workers
- Architecture selection based on query complexity

Requirements: langgraph, langchain-openai, faiss-cpu, python-dotenv
"""

# NOTE: added (macOS OpenMP fix for FAISS)
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json

from dotenv import load_dotenv
from typing import TypedDict

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

load_dotenv()

# NOTE: cheapest model; gpt-5-nano only accepts temperature=1 (video uses 0)
MODEL = "gpt-5-nano"
EMBEDDING_MODEL = "text-embedding-3-small"


# =============================================================================
# Shared: Product Knowledge Base & Tools
# =============================================================================

def load_product_store() -> FAISS:
    """Load TechGear Shop products into FAISS."""
    data_path = os.path.join(os.path.dirname(__file__), "data", "products.json")
    with open(data_path) as f:
        products = json.load(f)

    documents = []
    for p in products:
        content = (
            f"Product: {p['name']} | Brand: {p['brand']} | "
            f"Price: ${p['price']} | Category: {p['category']}\n"
            f"{p['description']}\nFeatures: {', '.join(p['features'])}"
        )
        documents.append(Document(page_content=content, metadata=p))

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return FAISS.from_documents(documents, embeddings)


# Initialize store globally for tool access
_store = None


def _get_store() -> FAISS:
    global _store
    if _store is None:
        _store = load_product_store()
    return _store


@tool
def search_products(query: str) -> str:
    """Search for products matching the query in TechGear Shop catalog."""
    store = _get_store()
    docs = store.similarity_search(query, k=3)
    return "\n\n".join(doc.page_content for doc in docs)


@tool
def check_inventory(product_name: str) -> str:
    """Check if a product is currently in stock at TechGear Shop."""
    # Simulated inventory for demo purposes
    inventory = {
        "Sony WH-1000XM5": {"in_stock": True, "quantity": 15},
        "Bose QuietComfort Ultra": {"in_stock": True, "quantity": 8},
        "Apple AirPods Pro 2": {"in_stock": False, "restock": "2 weeks"},
        "Samsung Galaxy Buds 2 Pro": {"in_stock": True, "quantity": 22},
    }
    for name, status in inventory.items():
        if product_name.lower() in name.lower():
            if status["in_stock"]:
                return f"✓ {name} is in stock ({status['quantity']} available)"
            return f"✗ {name} is out of stock. Restock in: {status['restock']}"
    return f"Product '{product_name}' not found in inventory system."


@tool
def get_reviews(product_name: str) -> str:
    """Get customer review summary for a product."""
    # Simulated reviews for demo
    reviews = {
        "Sony WH-1000XM5": "4.7/5 - Praised for noise cancellation and comfort. Some note the price.",
        "Bose QuietComfort Ultra": "4.6/5 - Excellent spatial audio. Premium build quality.",
        "Apple AirPods Pro 2": "4.8/5 - Great Apple ecosystem integration. Compact design.",
    }
    for name, summary in reviews.items():
        if product_name.lower() in name.lower():
            return f"Reviews for {name}: {summary}"
    return f"No reviews found for '{product_name}'."


# =============================================================================
# ARCHITECTURE 1: ReAct Agent
# =============================================================================

def build_react_agent():
    """Build a ReAct agent using LangGraph's prebuilt helper."""
    llm = ChatOpenAI(model=MODEL, temperature=1)
    tools = [search_products, check_inventory, get_reviews]

    system_prompt = (
        "You are a product assistant for TechGear Shop. "
        "Think step by step about which tool to use. "
        "After each tool result, decide if you need more information."
    )

    # NOTE: video calls langchain 1.x `create_agent(llm, tools, system_prompt=...)`;
    # with langgraph 0.2.x the equivalent is create_react_agent(state_modifier=...)
    return create_react_agent(llm, tools, state_modifier=system_prompt)


# =============================================================================
# ARCHITECTURE 2: Plan-and-Execute Agent
# =============================================================================

class PlanExecuteState(TypedDict):
    query: str
    plan: list
    current_step: int
    step_results: list
    final_answer: str


def create_plan(state: PlanExecuteState) -> PlanExecuteState:
    """Create a complete execution plan upfront."""
    llm = ChatOpenAI(model=MODEL, temperature=1)

    prompt = f"""Create a step-by-step plan to answer: {state['query']}

Return a JSON list of 2-4 short action steps.
Example: ["Search for Sony headphones", "Check inventory for top result"]

Return JSON array only:"""

    response = llm.invoke(prompt)
    try:
        plan = json.loads(response.content)
    except json.JSONDecodeError:
        plan = [f"Search for information about: {state['query']}"]

    return {"plan": plan, "current_step": 0, "step_results": []}


def execute_step(state: PlanExecuteState) -> PlanExecuteState:
    """Execute the current step in the plan."""
    step = state["plan"][state["current_step"]]
    step_lower = step.lower()

    # Route to appropriate tool based on step description
    if "search" in step_lower or "find" in step_lower:
        result = search_products.invoke(state["query"])
    elif "review" in step_lower:
        result = get_reviews.invoke(state["query"])
    elif "inventory" in step_lower or "stock" in step_lower:
        result = check_inventory.invoke(state["query"])
    else:
        result = search_products.invoke(step)

    return {
        "step_results": state["step_results"] + [{"step": step, "result": result}],
        "current_step": state["current_step"] + 1,
    }


def synthesize_results(state: PlanExecuteState) -> PlanExecuteState:
    """Combine all step results into a final answer."""
    llm = ChatOpenAI(model=MODEL, temperature=1)

    results_text = "\n\n".join(
        f"Step: {r['step']}\nResult: {r['result'][:300]}"
        for r in state["step_results"]
    )

    prompt = f"""Based on the following research, answer the user's question.

Question: {state['query']}

Research:
{results_text}

Provide a concise, helpful answer."""

    response = llm.invoke(prompt)
    return {"final_answer": response.content}


def plan_should_continue(state: PlanExecuteState) -> str:
    if state["current_step"] >= len(state["plan"]):
        return "synthesize"
    return "execute"


def build_plan_execute_agent():
    """Build a Plan-and-Execute agent graph."""
    graph = StateGraph(PlanExecuteState)

    # NOTE: video names this node "plan"; langgraph 0.2.x rejects a node name
    # that matches a state key, so it is "planner" here
    graph.add_node("planner", create_plan)
    graph.add_node("execute", execute_step)
    graph.add_node("synthesize", synthesize_results)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "execute")
    graph.add_conditional_edges(
        "execute",
        plan_should_continue,
        {"execute": "execute", "synthesize": "synthesize"},
    )
    graph.add_edge("synthesize", END)

    return graph.compile()


# =============================================================================
# DEMO EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("AGENT ARCHITECTURES - ReAct vs Plan-and-Execute")
    print("=" * 60)

    # Initialize product store
    _get_store()

    # --- Demo 1: ReAct Agent ---
    print("\n" + "=" * 60)
    print("ARCHITECTURE 1: ReAct Agent")
    print("=" * 60)

    react_agent = build_react_agent()
    query = "Find Sony headphones and check if they're in stock"
    print(f"\n  Query: {query}")

    result = react_agent.invoke({
        "messages": [HumanMessage(content=query)]
    })

    ai_msgs = [m for m in result["messages"]
               if hasattr(m, "content") and not getattr(m, "tool_calls", None)
               and m.type == "ai"]  # NOTE: added type check so only AI replies print
    if ai_msgs:
        print(f"  Answer: {ai_msgs[-1].content[:300]}...")

    # --- Demo 2: Plan-and-Execute Agent ---
    print("\n" + "=" * 60)
    print("ARCHITECTURE 2: Plan-and-Execute Agent")
    print("=" * 60)

    pe_agent = build_plan_execute_agent()
    # NOTE: invoke + print block inferred from the terminal output
    pe_query = "Compare Sony and Bose headphones, then check reviews for the cheaper one"
    print(f"\n  Query: {pe_query}")

    result = pe_agent.invoke({
        "query": pe_query,
        "plan": [],
        "current_step": 0,
        "step_results": [],
        "final_answer": "",
    })

    print("\n  Plan:")
    for i, step in enumerate(result["plan"], 1):
        print(f"    {i}. {step}")
    print(f"\n  Answer: {result['final_answer'][:300]}...")

    print("\n" + "=" * 60)
    print("Demo complete.")


# Expected output (from the video):
# ARCHITECTURE 1: Query: Find Sony headphones and check if they're in stock
#   Answer: ✓ Sony WH-1000XM5 is in stock (15 available)...
# ARCHITECTURE 2: Query: Compare Sony and Bose headphones, then check reviews for the cheaper one
#   Plan: 1. Research Sony and Bose headphones specifications and features
#         2. Compare prices of Sony and Bose headphones
#         3. Read reviews for the cheaper option
#         4. Consider factors such as sound quality, comfort, and durability ...
#   Answer: Based on the research, the Bose QuietComfort Ultra headphones are priced at $429.99 ...
