"""
Course 2, Module 1 Demo: RAG Pipeline
TechGear Shop Product Q&A

Steps: load -> chunk -> vector store -> retriever -> RAG chain (LCEL)

Requirements: langchain, langchain-openai, langchain-community, faiss-cpu, python-dotenv
"""
# NOTE: the top of the file (docstring/imports) was not visible in the clips;
# the imports below are the ones the code needs.

import os
import json

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

load_dotenv()


# =============================================================================
# STEP 1: Load Documents
# =============================================================================

def load_product_data(file_path: str) -> list[Document]:
    """Load TechGear Shop product catalog as LangChain Documents."""
    with open(file_path) as f:
        products = json.load(f)

    documents = []
    for product in products:
        content = f"""Product: {product['name']}
Brand: {product['brand']}
Price: ${product['price']}
Category: {product['category']}
Description: {product['description']}
Features: {', '.join(product['features'])}"""

        documents.append(Document(
            page_content=content,
            metadata={
                "product_id": product["id"],
                "brand": product["brand"],
                "category": product["category"],
            }
        ))

    return documents


# =============================================================================
# STEP 2: Split into Chunks
# =============================================================================

def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split documents into smaller chunks for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " "]
    )

    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks from {len(documents)} documents")
    return chunks


# =============================================================================
# STEP 3: Create Vector Store
# =============================================================================

def create_vector_store(chunks: list[Document]) -> FAISS:
    """Create a FAISS vector store from document chunks."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # Optionally save for later use
    index_dir = os.path.join(os.path.dirname(__file__), "product_index")
    vector_store.save_local(index_dir)
    print("Vector store created and saved to 'product_index/'")

    return vector_store


# =============================================================================
# STEP 4: Build Retriever
# =============================================================================

def create_retriever(vector_store: FAISS, k: int = 4):
    """Create a retriever that finds the top-k most similar documents."""
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

    return retriever


# =============================================================================
# STEP 5: Build RAG Chain
# =============================================================================

def format_docs(docs: list[Document]) -> str:
    """Format retrieved documents into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def create_rag_chain(retriever):
    """Build the complete RAG chain using LCEL."""

    template = """You are a helpful product assistant for TechGear Shop.
Use the context below to answer the customer's question.
Recommend relevant products when the context contains matching items.
Only say "I don't have that information" if the context contains
no products or information related to the question.

Context:
{context}

Question: {question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatOpenAI(model="gpt-5-nano", temperature=1)  # cheapest; gpt-5 models only allow temperature=1

    # LCEL chain: retrieve -> format -> prompt -> generate -> parse
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


# =============================================================================
# DEMO EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("RAG PIPELINE DEMO - TechGear Shop Product Q&A")
    print("=" * 60)

    # Step 1: Load
    data_path = os.path.join(os.path.dirname(__file__), "data", "products.json")
    docs = load_product_data(data_path)
    print(f"\nLoaded {len(docs)} products")

    # Step 2: Chunk
    chunks = chunk_documents(docs)

    # Step 3: Vector store
    vector_store = create_vector_store(chunks)

    # Step 4: Retriever
    retriever = create_retriever(vector_store, k=4)

    # Test retrieval
    print("\n--- Testing Retrieval ---")
    query = "What headphones have the best noise cancellation?"
    relevant_docs = retriever.invoke(query)
    for i, doc in enumerate(relevant_docs, 1):
        print(f"\n  Document {i}:")
        print(f"  {doc.page_content[:150]}...")

    # Step 5: RAG chain
    rag_chain = create_rag_chain(retriever)

    # --- Test Queries ---
    print("\n" + "=" * 60)
    print("TESTING RAG CHAIN")
    print("=" * 60)

    queries = [
        "Compare Sony and Bose headphones",
        "Which headphones have the longest battery life?",
        "What's the best laptop for software development?",
        "What's the weather today?",  # Out-of-scope guardrail test
    ]

    for query in queries:
        print(f"\nQ: {query}")
        try:
            response = rag_chain.invoke(query)
            print(f"A: {response}")
        except Exception as e:
            print(f"Error: {e}")


# Expected output (from the video, abridged):
# Loaded 8 products
# Created 8 chunks from 8 documents
# Vector store created and saved to 'product_index/'
#
# --- Testing Retrieval ---
#   Document 1: Sony WH-1000XM5 (Sony, $349.99, headphones)
#   ...
#   Document 3: Samsung Galaxy Buds 2 Pro (Samsung, $179.99, earbuds)
#   Document 4: Apple AirPods Pro 2 (Apple, $249.99, earbuds)
#
# Q: Compare Sony and Bose headphones
# A: Sony WH-1000XM5 ($349.99, 30-hour battery) vs Bose QuietComfort Ultra
#    ($429.99, 24-hour battery); Sony lasts longer and is cheaper, Bose has
#    immersive audio with head tracking and premium comfort materials.
# Q: Which headphones have the longest battery life?
# A: The Sony WH-1000XM5 headphones have the longest battery life with up to 30 hours.
# Q: What's the best laptop for software development?
# A: Both the Dell XPS 15 and the MacBook Pro 16-inch could be suitable...
# Q: What's the weather today?
# A: I don't have that information.
