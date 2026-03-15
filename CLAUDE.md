# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a minimal, experimental RAG (Retrieval-Augmented Generation) system codebase designed for experimenting with different chunking methods and retrieval techniques. Built with Chonkie for advanced chunking capabilities and LlamaIndex for RAG operations, it supports multiple vector databases, embedding models, and LLMs through configuration-driven flexibility. The codebase follows functional programming principles and emphasizes maintainability.

## Environment Setup

The project uses Python virtual environments for dependency management:

```bash
# Activate virtual environment
source .venv/bin/activate

# Deactivate when done
deactivate

# Install new dependencies (always activate venv first)
source .venv/bin/activate && pip install <package-name>

# Install core dependencies
source .venv/bin/activate && pip install chonkie llama-index chromadb faiss-cpu sentence-transformers

# Install optional vector database extras
pip install "chonkie[chroma]" "chonkie[qdrant]" "chonkie[pgvector]"

# Update requirements after installing packages
pip freeze > requirements.txt
```

## Development Commands

```bash
# Setup virtual environment (if not already done)
python -m venv .venv
source .venv/bin/activate

# Install dependencies (when requirements.txt exists)
pip install -r requirements.txt

# Run the main application (once created)
python main.py

# Run specific experiments
python experiments/<experiment_name>.py

# Run tests (once test framework is added)
python -m pytest

# Format code (once formatter is added)
black .
isort .

# Type checking (once mypy is added)
mypy .
```

## Architecture Principles

- **Functional Programming Style**: Prefer pure functions, immutability, and composition
- **Chonkie for Chunking**: Leverage Chonkie's advanced chunking capabilities with functional wrappers
- **LlamaIndex for RAG**: Built on LlamaIndex for retrieval and generation operations
- **Configuration-Driven**: All components (chunkers, embeddings, vector stores, LLMs) configurable via config files
- **Vector Store Agnostic**: Support multiple vector databases through unified interface
- **Embedding Model Flexible**: Support various embedding models via Chonkie's embedding system
- **Minimal Dependencies**: Only add dependencies that are truly necessary
- **Modular Design**: Separate chunking, embedding, vector storage, retrieval, and evaluation
- **Experimental Structure**: Each experiment should be self-contained and reproducible

## Expected Code Structure

```
rag/
├── chunkers/          # Chonkie-based chunking strategies
│   ├── __init__.py
│   ├── base.py        # Functional wrappers for Chonkie chunkers
│   ├── recursive.py   # RecursiveChunker wrapper
│   ├── semantic.py    # SemanticChunker wrapper
│   ├── late.py        # LateChunker wrapper
│   └── token.py       # TokenChunker wrapper
├── embeddings/        # Embedding model integrations
│   ├── __init__.py
│   ├── base.py        # Base embedding interface
│   ├── sentence_transformers.py  # SentenceTransformers models
│   ├── openai.py      # OpenAI embeddings (optional)
│   └── custom.py      # Custom embedding implementations
├── vector_stores/     # Multiple vector database implementations
│   ├── __init__.py
│   ├── base.py        # Abstract base for vector stores
│   ├── chroma.py      # ChromaDB implementation
│   ├── faiss.py       # FAISS implementation
│   ├── qdrant.py      # Qdrant implementation (optional)
│   └── pgvector.py    # PostgreSQL pgvector implementation
├── retrieval/         # Retrieval methods using LlamaIndex
│   ├── __init__.py
│   ├── base.py        # Abstract base for retrievers
│   ├── vector.py      # Vector similarity search
│   ├── bm25.py        # BM25 retrieval
│   └── hybrid.py      # Hybrid approaches
├── evaluation/        # Evaluation metrics and tools
│   ├── __init__.py
│   ├── metrics.py     # Evaluation metrics
│   └── benchmarks.py  # Benchmark datasets
├── experiments/       # Individual experiments
├── data/              # Sample datasets and documents
├── config/            # Configuration management
│   ├── __init__.py
│   ├── base_config.py # Configuration data classes
│   ├── chunking_configs.py  # Chunking strategy configurations
│   ├── embedding_configs.py # Embedding model configurations
│   ├── vector_store_configs.py # Vector DB configurations
│   └── experiment_configs.py   # Complete experiment configurations
├── main.py            # Main application entry point
└── requirements.txt   # Python dependencies
```

## Key Development Guidelines

- Always work within the activated virtual environment
- Use type hints for all function parameters and return values
- Write docstrings for all modules, classes, and functions
- Keep experiments reproducible with fixed random seeds
- Use functional composition over object-oriented hierarchies where possible
- Prefer configuration over hard-coded parameters
- Document experiment results and findings
- Use Chonkie's functional APIs and create functional wrappers for OOP components
- Each vector store implementation should conform to the same functional interface
- Configuration objects should be immutable and type-annotated dataclasses
- Support hot-swapping of components through configuration without code changes

## Virtual Environment Management

This project strictly uses Python virtual environments. Before any development work:

1. Always activate the virtual environment: `source .venv/bin/activate`
2. Install new packages only within the activated environment
3. Update requirements.txt after adding dependencies: `pip freeze > requirements.txt`
4. Deactivate when switching projects: `deactivate`

## Core Dependencies

- **chonkie**: Advanced chunking library with embedding support
- **llama-index**: RAG framework for retrieval and generation
- **chromadb**: Local vector database for development
- **faiss-cpu**: Fast similarity search library  
- **sentence-transformers**: Embedding models (integrated via Chonkie)
- **Optional Chonkie extensions**: `chonkie[chroma]`, `chonkie[qdrant]`, `chonkie[pgvector]`
- **Optional**: pinecone-client for cloud vector storage

## Flexible Component Support

### Chunking Strategies (via Chonkie)
- **RecursiveChunker**: Splits text recursively by separators
- **SemanticChunker**: Splits by semantic similarity using embeddings
- **LateChunker**: Combines recursive + semantic approaches
- **TokenChunker**: Fixed-size token-based chunking

### Embedding Models (via Chonkie)
- **SentenceTransformers**: Wide variety of pre-trained models
- **OpenAI Embeddings**: API-based embeddings (optional)
- **Custom Models**: Support for local/custom embedding models
- **Model2Vec**: Fast static embeddings

### Vector Databases
- **ChromaDB**: Local development and small datasets (via Chonkie handshake)
- **FAISS**: Fast in-memory similarity search
- **Qdrant**: Open-source vector database (via Chonkie handshake)  
- **PostgreSQL + pgvector**: SQL database with vector extensions (via Chonkie handshake)
- **Pinecone**: Managed cloud vector database

### Configuration-Driven Architecture
All components are configurable through config files, enabling:
- Hot-swapping chunking strategies without code changes
- Switching embedding models via configuration
- Changing vector databases through config updates
- Mixing and matching components for experiments
