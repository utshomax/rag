"""
RAG Pipeline module - unified interface for chunking, embedding, and vector storage.
Provides high-level functional interfaces for complete RAG workflows.
"""

from .pipeline import RAGPipeline, create_rag_pipeline_from_config
from .unified_interface import (
    chunk_and_embed,
    chunk_embed_and_store,
    search_and_retrieve,
    complete_rag_workflow
)

__all__ = [
    "RAGPipeline",
    "create_rag_pipeline_from_config", 
    "chunk_and_embed",
    "chunk_embed_and_store",
    "search_and_retrieve",
    "complete_rag_workflow"
]