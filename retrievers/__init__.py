"""
Retrievers module for RAG system.
Provides functional interfaces to all LlamaIndex retrievers with unified API.
"""

from .base import (
    BaseRetrieverWrapper,
    RetrieverFactory,
    create_retriever_from_config,
    create_retriever_from_storage_context
)
from .implementations import (
    VectorRetrieverWrapper,
    BM25RetrieverWrapper,
    HybridRetrieverWrapper,
    FusionRetrieverWrapper,
    AutoRetrieverWrapper
)

__all__ = [
    "BaseRetrieverWrapper",
    "RetrieverFactory",
    "create_retriever_from_config",
    "create_retriever_from_storage_context",
    "VectorRetrieverWrapper",
    "BM25RetrieverWrapper",
    "HybridRetrieverWrapper",
    "FusionRetrieverWrapper",
    "AutoRetrieverWrapper"
]
