# Reference of the course (Board Infinity)

RAG Systems & Agentic Workflows with Pinecone and LangGraph
https://www.coursera.org/learn/rag-systems-agentic-workflows-with-pinecone-and-langgraph

# RAG and Agent Workflows

A collection of runnable Python demos for retrieval-augmented generation (RAG), vector databases, LangGraph agents, and LLM observability. The examples use a fictional **TechGear Shop** catalog and OpenAI models to demonstrate increasingly advanced retrieval workflows.

## What is included

### Module 1 — RAG basics

- OpenAI text embeddings
- Cosine-similarity search with NumPy
- A complete LangChain RAG pipeline using FAISS
- RAG evaluation with RAGAS and custom LLM-as-judge scoring

### Module 2 — Vector databases

- Local FAISS and Chroma indexes
- Pinecone serverless vector search
- Query expansion, transformation, metadata filtering, and HyDE
- Dense and BM25 hybrid search
- Chunking and ingestion strategies
- A multi-source product knowledge base

### Module 3 — Agent workflows

- Context-aware conversational agents
- LangGraph state graphs and routing
- ReAct, plan-and-execute, and supervisor patterns
- Long-term memory
- Multi-step retrieval agents

### Module 4 — Observability and optimization

- LangSmith tracing
- Langfuse integration
- Query transformation and reranking
- RAG pipeline latency, relevance, and cost optimization

## Project structure

```text
rag_project/
├── src/
│   ├── module1_rag_basics/
│   ├── module2_vector_dbs/
│   ├── module3_workflows/
│   └── module4_observability/
├── .env.example
├── requirements.txt
└── readme.md
```

Each module contains standalone scripts that can be run from the repository root. Sample product, review, and FAQ data live beside the scripts that use them. Some local FAISS and Chroma indexes are also included and may be recreated by their corresponding demos.

## Requirements

- Python 3.10 or newer
- An OpenAI API key
- A Pinecone API key for the Pinecone examples only
- Optional LangSmith or Langfuse credentials for observability demos

The dependency pins intentionally use NumPy 1.x and OpenAI 1.x because the included LangChain integrations are not compatible with NumPy 2.x or OpenAI 2.x/3.x.

## Setup

From the `rag_project` directory:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

If `.venv` already exists, only activate it and install the requirements:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Copy the environment template:

```bash
cp .env.example .env
```

Add your credentials to `.env`:

```env
OPENAI_API_KEY=your_openai_api_key
PINECONE_API_KEY=your_pinecone_api_key

# Optional model overrides
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

# Optional LangSmith tracing
LANGCHAIN_TRACING_V2=false
LANGCHAIN_API_KEY=
LANGCHAIN_PROJECT=course2-rag-workflows

# Optional Langfuse tracing
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com
```

Never commit `.env`; it is excluded by `.gitignore`.

## Running the demos

Run commands from the `rag_project` root with the virtual environment active.

### Module 1

```bash
python src/module1_rag_basics/01_embeddings_demo.py
python src/module1_rag_basics/02_similarity_search.py
python src/module1_rag_basics/03_rag_pipeline.py
python src/module1_rag_basics/04_rag_evaluation.py
```

### Module 2

```bash
python src/module2_vector_dbs/01_faiss_chroma_demo.py
python src/module2_vector_dbs/02_pinecone_demo.py
python src/module2_vector_dbs/03_query_optimization.py
python src/module2_vector_dbs/04_hybrid_search.py
python src/module2_vector_dbs/05_ingestion_chunking.py
python src/module2_vector_dbs/06_build_knowledge_base.py
```

The Pinecone demo requires `PINECONE_API_KEY`. Local FAISS and Chroma demos do not require a hosted vector database, but creating embeddings still calls the OpenAI API.

### Module 3

```bash
python src/module3_workflows/01_context_aware_agents.py
python src/module3_workflows/02_intro_langgraph.py
python src/module3_workflows/04_agent_architectures.py
python src/module3_workflows/05_long_term_memory.py
python src/module3_workflows/06_multi_step_agents.py
```

### Module 4

```bash
python src/module4_observability/02_langsmith_tracing.py
python src/module4_observability/03_langfuse_alternative.py
python src/module4_observability/04_query_transformation_reranking.py
python src/module4_observability/05_pipeline_optimization.py
```

The observability scripts can run without tracing credentials where their built-in fallback permits it. Add LangSmith or Langfuse credentials to record live traces.

## API usage and generated files

Most demos call OpenAI for embeddings or chat completions and may incur API charges. RAGAS evaluation can make several model calls per test sample.

Vector-store demos may create or update directories such as:

```text
product_index/
faiss_product_index/
chroma_db/
techgear_index/
techgear_kb_index/
```

Delete those generated indexes when you want to rebuild them from the source JSON data.

## Troubleshooting

### Dependency conflicts

Confirm that the project virtual environment is active:

```bash
which python
python -m pip check
```

The interpreter path should end in `rag_project/.venv/bin/python`. If NumPy 2.x or OpenAI 2.x/3.x appears, reinstall the project pins:

```bash
python -m pip install --force-reinstall "numpy==1.26.4" "openai==1.109.1"
python -m pip install -r requirements.txt
```

### Missing API key

Ensure `.env` exists in the project root and contains `OPENAI_API_KEY`. The scripts use `python-dotenv` to load it automatically.

### macOS OpenMP error

Several FAISS examples set `KMP_DUPLICATE_LIB_OK=TRUE` themselves to work around duplicate OpenMP runtime errors on macOS. Activate the project venv and run the script from the repository root if the error persists.
