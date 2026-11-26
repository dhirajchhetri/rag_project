"""
Course 2, Module 3 Demo: Introduction to LangGraph
NOTE: docstring reconstructed - the top of the file was not shown in the clips.

Demonstrates:
- A simple linear StateGraph
- Conditional routing between handler nodes
- LangGraph with an LLM node and message state (add_messages)

Requirements: langgraph, langchain-openai, python-dotenv
"""

from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

load_dotenv()

# NOTE: cheapest model; gpt-5-nano only accepts temperature=1 (video uses 0)
MODEL = "gpt-5-nano"


# =============================================================================
# STEP 1: Simple Linear Graph
# NOTE: inferred - only the demo call `build_simple_graph()` was shown
# =============================================================================

class SimpleState(TypedDict):
    input: str
    output: str


def process_node(state: SimpleState) -> SimpleState:
    """Uppercase the input - a trivial node to show state flowing through."""
    return {"input": state["input"], "output": state["input"].upper()}


def build_simple_graph():
    """Build a one-node graph and run it once."""
    graph = StateGraph(SimpleState)
    graph.add_node("process", process_node)
    graph.set_entry_point("process")
    graph.add_edge("process", END)
    app = graph.compile()
    return app.invoke({"input": "hello langgraph", "output": ""})


# =============================================================================
# STEP 2: Conditional Routing
# NOTE: inferred from the terminal output (Type / [X Handler] responses)
# =============================================================================

class RouterState(TypedDict):
    query: str
    query_type: str
    response: str


def classify_query(state: RouterState) -> RouterState:
    """Classify the query with simple keyword rules."""
    q = state["query"].lower()
    if any(w in q for w in ["price", "cost", "cheap", "how much"]):
        query_type = "pricing"
    elif any(w in q for w in ["spec", "battery", "feature", "weight"]):
        query_type = "features"
    else:
        query_type = "general"
    return {"query_type": query_type}


def pricing_handler(state: RouterState) -> RouterState:
    return {"response": f"[Pricing Handler] Checking prices for: {state['query']}"}


def features_handler(state: RouterState) -> RouterState:
    return {"response": f"[Features Handler] Looking up specs for: {state['query']}"}


def general_handler(state: RouterState) -> RouterState:
    return {"response": f"[General Handler] Answering: {state['query']}"}


def route_query(state: RouterState) -> str:
    """Pick the next node based on query_type."""
    return state["query_type"]


def build_router_graph():
    """Build a graph that routes to a handler based on query type."""
    graph = StateGraph(RouterState)
    graph.add_node("classify", classify_query)
    graph.add_node("pricing", pricing_handler)
    graph.add_node("features", features_handler)
    graph.add_node("general", general_handler)

    graph.set_entry_point("classify")
    graph.add_conditional_edges(
        "classify",
        route_query,
        {"pricing": "pricing", "features": "features", "general": "general"},
    )
    for node in ["pricing", "features", "general"]:
        graph.add_edge(node, END)

    return graph.compile()


# =============================================================================
# STEP 3: LangGraph with LLM Integration
# =============================================================================

class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


def chatbot_node(state: ChatState) -> ChatState:
    """LLM node that processes messages."""
    llm = ChatOpenAI(model=MODEL, temperature=1)
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def build_llm_graph():
    """Build a simple chatbot graph with an LLM node."""
    graph = StateGraph(ChatState)
    graph.add_node("chatbot", chatbot_node)
    graph.set_entry_point("chatbot")
    graph.add_edge("chatbot", END)
    return graph.compile()


# =============================================================================
# DEMO EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("INTRO TO LANGGRAPH - TechGear Shop")  # NOTE: title inferred
    print("=" * 60)

    # --- Demo 1: Simple Graph ---
    print("\n" + "-" * 60)
    print("PART 1: Simple Linear Graph")
    print("-" * 60)

    result = build_simple_graph()
    print(f"\n  Input:  {result.get('input', '')}")
    print(f"  Output: {result['output']}")

    # --- Demo 2: Conditional Routing ---
    print("\n" + "-" * 60)
    print("PART 2: Conditional Routing")
    print("-" * 60)

    router = build_router_graph()

    test_queries = [
        "How much do Sony headphones cost?",
        "What are the battery specs for AirPods?",
        "Tell me about your return policy",
    ]

    for q in test_queries:
        result = router.invoke({"query": q, "query_type": "", "response": ""})
        print(f"\n  Query:    {q}")
        print(f"  Type:     {result['query_type']}")
        print(f"  Response: {result['response']}")

    # --- Demo 3: LLM Integration ---
    print("\n" + "-" * 60)
    print("PART 3: LangGraph with LLM")
    print("-" * 60)

    llm_app = build_llm_graph()
    result = llm_app.invoke({
        "messages": [
            HumanMessage(content="What are the best noise-canceling headphones for commuting?")
        ]
    })

    ai_response = result["messages"][-1].content
    print(f"\n  Question: What are the best noise-canceling headphones for commuting?")
    print(f"  Answer:   {ai_response[:300]}...")

    print("\n" + "=" * 60)
    print("Demo complete.")


# Expected output (from the video):
# PART 2: How much do Sony headphones cost? -> pricing
#           [Pricing Handler] Checking prices for: How much do Sony headphones cost?
#         What are the battery specs for AirPods? -> features
#           [Features Handler] Looking up specs for: What are the battery specs for AirPods?
#         Tell me about your return policy -> general
#           [General Handler] Answering: Tell me about your return policy
# PART 3: Answer: Some of the best noise-canceling headphones for commuting are:
#         1. Sony WH-1000XM4  2. Bose QuietComfort 35 II  3. Sennheiser PXC 550-II ...
