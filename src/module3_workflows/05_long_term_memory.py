"""
Course 2, Module 3 Demo: Long-Term Memory Agents
Video: C2M3_06 - Long-Term Memory Agents

Demonstrates:
- LangGraph checkpointing with SqliteSaver for session persistence
- Custom JSON-based long-term memory store
- Memory-aware agent that extracts and recalls user facts
- Vector-based semantic memory for relevant recall

Requirements: langgraph, langchain-openai, faiss-cpu, python-dotenv
"""

import os
import json
from datetime import datetime

from dotenv import load_dotenv
from typing import TypedDict, Annotated

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, END, add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# NOTE: not visible in the clips; set to whatever your course .env / README uses
MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")


# ============================================================
# STEP 1: LangGraph Checkpointing -- Session Persistence
# ============================================================

class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


def chatbot_node(state: ChatState) -> ChatState:
    """LLM node that processes messages."""
    llm = ChatOpenAI(model=MODEL, temperature=0)
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def demo_checkpointing():
    """Demonstrate LangGraph checkpointing for session persistence."""
    # Build graph with in-memory checkpointer
    graph = StateGraph(ChatState)
    graph.add_node("chatbot", chatbot_node)
    graph.set_entry_point("chatbot")
    graph.add_edge("chatbot", END)

    checkpointer = MemorySaver()
    app = graph.compile(checkpointer=checkpointer)

    # Same thread_id = same conversation memory
    config = {"configurable": {"thread_id": "user_123"}}

    # First message
    result1 = app.invoke(
        {"messages": [HumanMessage(content="I prefer Sony products and my budget is $400.")]},
        config=config,
    )
    print(f"  Turn 1: {result1['messages'][-1].content[:200]}...")

    # Follow-up -- agent should remember Sony preference
    result2 = app.invoke(
        {"messages": [HumanMessage(content="What headphones do you recommend?")]},
        config=config,
    )
    print(f"  Turn 2: {result2['messages'][-1].content[:200]}...")

    return app


# ============================================================
# STEP 2: Custom Long-Term Memory Store
# ============================================================

class LongTermMemory:
    """JSON-based persistent memory store for agent facts."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or os.path.join(
            os.path.dirname(__file__), "agent_memory.json"
        )
        self.memory = self._load()

    def _load(self) -> dict:
        try:
            with open(self.db_path) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def _save(self):
        with open(self.db_path, "w") as f:
            json.dump(self.memory, f, indent=2)

    def remember(self, user_id: str, key: str, value):
        """Store a fact about a user."""
        if user_id not in self.memory:
            self.memory[user_id] = {}
        self.memory[user_id][key] = {
            "value": value,
            "timestamp": datetime.now().isoformat(),
        }
        self._save()

    def recall(self, user_id: str, key: str = None):
        """Retrieve memories for a user."""
        user_mem = self.memory.get(user_id, {})
        if key:
            return user_mem.get(key, {}).get("value")
        return {k: v["value"] for k, v in user_mem.items()}

    def get_context(self, user_id: str) -> str:
        """Get formatted context string for prompts."""
        memories = self.recall(user_id)
        if not memories:
            return "No previous interactions recorded."
        return "\n".join(f"- {k}: {v}" for k, v in memories.items())


# ============================================================
# STEP 3: Memory-Aware Agent
# ============================================================

class MemoryAwareAgent:
    """Agent that extracts facts from conversations and recalls them later."""

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.memory = LongTermMemory()
        self.llm = ChatOpenAI(model=MODEL, temperature=0)

    def extract_and_store_facts(self, message: str, response: str):
        """Extract memorable facts from a conversation exchange."""
        prompt = f"""Extract any user preferences or facts worth remembering.

User: {message}
Assistant: {response}

Return JSON only: {{"facts": [{{"key": "...", "value": "..."}}]}}
Return empty list if nothing worth remembering."""

        try:
            result = self.llm.invoke(prompt)
            facts = json.loads(result.content).get("facts", [])
            for fact in facts:
                self.memory.remember(self.user_id, fact["key"], fact["value"])
                print(f"    [Stored] {fact['key']}: {fact['value']}")
        except (json.JSONDecodeError, KeyError):
            pass

    def chat(self, message: str) -> str:
        """Chat with memory context."""
        memory_context = self.memory.get_context(self.user_id)

        prompt = f"""You are a helpful product assistant for TechGear Shop.

User Memory:
{memory_context}

User: {message}"""
        # NOTE: lines below were not visible in the clips; reconstructed from the output
        response = self.llm.invoke(prompt).content
        self.extract_and_store_facts(message, response)
        return response


# ============================================================
# STEP 4: Vector-Based Semantic Memory
# ============================================================

class SemanticMemory:
    """Vector-based memory for semantic recall of past interactions."""

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        self.memories: list[Document] = []
        self._store = None

    def add_memory(self, content: str):
        """Add a memory with semantic embedding."""
        doc = Document(
            page_content=content,
            metadata={
                "user_id": self.user_id,
                "timestamp": datetime.now().isoformat(),
            },
        )
        self.memories.append(doc)
        # Rebuild index with new memory
        self._store = FAISS.from_documents(self.memories, self.embeddings)

    def recall_relevant(self, query: str, k: int = 2) -> list[str]:
        """Recall memories most relevant to the query."""
        if not self._store:
            return []
        results = self._store.similarity_search(query, k=k)
        return [doc.page_content for doc in results]


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LONG-TERM MEMORY AGENTS -- TechGear Shop")
    print("=" * 60)

    # --- Demo 1: LangGraph Checkpointing ---
    print("\n" + "-" * 60)
    print("PART 1: LangGraph Checkpointing (Session Persistence)")
    print("-" * 60)
    demo_checkpointing()

    # --- Demo 2: Custom Memory Store ---
    print("\n" + "-" * 60)
    print("PART 2: Custom Long-Term Memory")
    print("-" * 60)

    memory = LongTermMemory()
    memory.remember("demo_user", "budget", "$300")
    memory.remember("demo_user", "preferred_brand", "Sony")
    memory.remember("demo_user", "use_case", "commuting")

    print("\n  Stored memories:")
    print(f"  {memory.get_context('demo_user')}")

    print(f"\n  Recall 'budget': {memory.recall('demo_user', 'budget')}")

    # --- Demo 3: Memory-Aware Agent ---
    print("\n" + "-" * 60)
    print("PART 3: Memory-Aware Agent")
    print("-" * 60)

    agent = MemoryAwareAgent("demo_user_2")

    conversations = [
        "I'm looking for headphones. My budget is $350.",
        "I mostly use them for commuting on the train.",
        "What do you recommend based on what you know about me?",
    ]

    for msg in conversations:
        print(f"\n  👤 User: {msg}")
        response = agent.chat(msg)
        print(f"  🤖 Agent: {response[:250]}...")

    # --- Demo 4: Semantic Memory ---
    print("\n" + "-" * 60)
    print("PART 4: Semantic Memory (Vector-Based Recall)")
    print("-" * 60)

    sem_mem = SemanticMemory("user_789")
    sem_mem.add_memory("User prefers wireless headphones for gym use")
    sem_mem.add_memory("User bought Sony WH-1000XM4 last year")
    sem_mem.add_memory("User works from home and needs a good microphone")

    query = "headphones for video calls"
    relevant = sem_mem.recall_relevant(query)
    print(f"\n  Query: '{query}'")
    print("  Relevant memories:")
    for m in relevant:
        print(f"    - {m}")

    # Cleanup temp memory file
    mem_path = os.path.join(os.path.dirname(__file__), "agent_memory.json")
    if os.path.exists(mem_path):
        os.remove(mem_path)

    print("\n" + "=" * 60)
    print("Demo complete.")
