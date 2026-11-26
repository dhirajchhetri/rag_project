"""
Course 2, Module 3 Demo: Context-Aware Agents
Video: C2M3_02 - Context-Aware Agents

Demonstrates:
- Query rewriting with conversation context
- Conversation memory with ConversationBufferWindowMemory
- User preference tracking
- Context-aware RAG chain combining all context layers

Requirements: langchain, langchain-openai, faiss-cpu, python-dotenv
"""

# NOTE: added (same macOS OpenMP fix used in module 2)
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS

load_dotenv()

# NOTE: video uses gpt-3.5-turbo with temperature=0; using cheapest gpt-5-nano,
# which only accepts temperature=1
MODEL = "gpt-5-nano"
EMBEDDING_MODEL = "text-embedding-3-small"


# =============================================================================
# STEP 1: Build a Product Knowledge Base
# =============================================================================

def load_product_store() -> FAISS:
    """Load TechGear Shop products into a FAISS vector store."""
    data_path = os.path.join(os.path.dirname(__file__), "data", "products.json")
    with open(data_path) as f:
        products = json.load(f)

    documents = []
    for product in products:
        content = (
            f"Product: {product['name']}\n"
            f"Brand: {product['brand']}\n"
            f"Price: ${product['price']}\n"
            f"Category: {product['category']}\n"
            f"Description: {product['description']}\n"
            f"Features: {', '.join(product['features'])}"
        )
        documents.append(Document(
            page_content=content,
            metadata={
                "product_id": product["id"],
                "brand": product["brand"],
                "category": product["category"],
                "price": product["price"],
            }
        ))

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return FAISS.from_documents(documents, embeddings)


# =============================================================================
# STEP 2: Query Rewriting with Conversation Context
# =============================================================================

def rewrite_query_with_context(query: str, chat_history: list) -> str:
    """Rewrite a follow-up query to be standalone using conversation context."""
    llm = ChatOpenAI(model=MODEL, temperature=1)

    prompt = ChatPromptTemplate.from_template("""
Given the conversation history and a new question, rewrite the question
to be standalone - include all necessary context from the history.

Chat History:
{history}

New Question: {question}

Standalone Question:""")

    history_text = "\n".join(
        f"Human: {h['human']}\nAssistant: {h['assistant']}"
        for h in chat_history
    )

    response = llm.invoke(prompt.format(history=history_text, question=query))
    return response.content


# =============================================================================
# STEP 3: User Preference Tracking
# =============================================================================

class UserContextManager:
    """Manage user preferences and purchase history."""

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.preferences = self._load_preferences()

    def _load_preferences(self) -> dict:
        """Load default preferences (in production, load from database)."""
        return {
            "preferred_brands": ["Sony", "Bose"],
            "price_range": {"min": 200, "max": 500},
            "use_cases": ["commute", "work from home"],
        }

    def get_context_prompt(self) -> str:
        """Generate a context string for inclusion in prompts."""
        return (
            f"User Preferences:\n"
            f"- Preferred brands: {', '.join(self.preferences['preferred_brands'])}\n"
            f"- Budget: ${self.preferences['price_range']['min']}"
            f"-${self.preferences['price_range']['max']}\n"
            f"- Primary use: {', '.join(self.preferences['use_cases'])}"
        )

    def update_preference(self, key: str, value):
        """Update a user preference."""
        self.preferences[key] = value


# =============================================================================
# STEP 4: Context-Aware RAG Agent
# =============================================================================

class ContextAwareRAGAgent:
    """Combines conversation context, user preferences, and retrieval."""

    def __init__(self, retriever, user_id: str):
        self.retriever = retriever
        self.user_context = UserContextManager(user_id)
        self.chat_history: list[dict] = []
        self.llm = ChatOpenAI(model=MODEL, temperature=1)

    def _format_docs(self, docs: list[Document]) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    def _format_history(self) -> str:
        return "\n".join(
            f"Human: {h['human']}\nAssistant: {h['assistant']}"
            for h in self.chat_history[-5:]  # keep last 5 exchanges
        )

    def query(self, user_input: str) -> str:
        """Process a user query with full context awareness."""
        # Step 1: Rewrite query with conversation context
        if self.chat_history:
            standalone_query = rewrite_query_with_context(
                user_input, self.chat_history
            )
            print(f"  [Rewritten query]: {standalone_query}")
        else:
            standalone_query = user_input

        # Step 2: Retrieve with context-enhanced query
        docs = self.retriever.invoke(standalone_query)

        # Step 3: Generate with all context layers
        prompt = f"""
{self.user_context.get_context_prompt()}

Retrieved Information:
{self._format_docs(docs)}

Conversation History:
{self._format_history()}

User Question: {user_input}

Provide a helpful, personalized response based on the user's preferences
and the retrieved product information."""

        response = self.llm.invoke(prompt)

        # Step 4: Update history
        self.chat_history.append({
            "human": user_input,
            "assistant": response.content,
        })

        return response.content


# =============================================================================
# DEMO EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("CONTEXT-AWARE AGENTS - TechGear Shop")
    print("=" * 60)

    # Build knowledge base
    print("\nLoading product knowledge base...")
    vector_store = load_product_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # --- Demo 1: Query Rewriting ---
    print("\n" + "-" * 60)
    print("PART 1: Query Rewriting with Context")
    print("-" * 60)

    history = [
        {
            "human": "Show me Sony headphones",
            "assistant": "Here are the Sony headphones we carry: Sony WH-1000XM5...",
        }
    ]
    follow_up = "What about the cheaper ones?"

    print(f"\n  History: 'Show me Sony headphones'")
    print(f"  Follow-up: '{follow_up}'")
    rewritten = rewrite_query_with_context(follow_up, history)
    print(f"  Rewritten: '{rewritten}'")

    # --- Demo 2: User Preferences ---
    print("\n" + "-" * 60)
    print("PART 2: User Preference Context")
    print("-" * 60)

    user_ctx = UserContextManager("user_123")
    print(f"\n{user_ctx.get_context_prompt()}")

    # --- Demo 3: Full Context-Aware Agent ---
    print("\n" + "-" * 60)
    print("PART 3: Context-Aware RAG Agent")
    print("-" * 60)

    agent = ContextAwareRAGAgent(retriever, "user_123")

    queries = [
        "What headphones do you recommend for commuting?",
        "How about something with longer battery life?",
        "Is the Sony one available under $400?",
    ]

    for q in queries:
        print(f"\n👤 User: {q}")
        response = agent.query(q)
        print(f"🤖 Agent: {response[:300]}...")

    print("\n" + "=" * 60)
    print("Demo complete.")


# Expected output (from the video):
# PART 1: History: 'Show me Sony headphones' / Follow-up: 'What about the cheaper ones?'
#         Rewritten: 'Can you show me cheaper Sony headphones?'
# PART 2: User Preferences: Sony, Bose / Budget: $200-$500 / commute, work from home
# PART 3: 👤 User: What headphones do you recommend for commuting?
#         🤖 Agent: Based on your preferences for Sony and Bose brands, as well as your
#         budget range of $200-$500, I recommend the Sony WH-1000XM5 or the Bose QuietComfort Ultra...
