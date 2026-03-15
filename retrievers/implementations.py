"""
Implementation of all LlamaIndex retrievers with unified functional interface.
Each wrapper provides a consistent API while leveraging specific retriever capabilities.
"""

from typing import Dict, Any, Optional

from llama_index.core.retrievers import BaseRetriever, VectorIndexRetriever, QueryFusionRetriever
from llama_index.core import StorageContext
from llama_index.core.vector_stores.types import MetadataFilters
from llama_index.retrievers.bm25 import BM25Retriever

from .base import BaseRetrieverWrapper, RetrieverFactory


class VectorRetrieverWrapper(BaseRetrieverWrapper):
    """Wrapper for LlamaIndex VectorIndexRetriever - semantic similarity search."""

    def create_retriever(self, storage_context: StorageContext, top_k: int = 5,
                        filters: Optional[MetadataFilters] = None, index=None, **kwargs) -> BaseRetriever:
        """Create vector retriever."""
        # Create vector retriever from the provided index
        retriever = index.as_retriever(
            similarity_top_k=top_k,
            filters=filters,
            **kwargs
        )

        return retriever

    def get_retriever_info(self) -> Dict[str, Any]:
        """Get vector retriever information."""
        return {
            "type": "vector",
            "description": "Semantic similarity search using vector embeddings"
        }


class BM25RetrieverWrapper(BaseRetrieverWrapper):
    """Wrapper for LlamaIndex BM25Retriever - keyword-based search."""

    def create_retriever(self, storage_context: StorageContext, top_k: int = 5,
                        filters: Optional[MetadataFilters] = None, index=None, **kwargs) -> BaseRetriever:
        """Create BM25 retriever."""
        # Create BM25 retriever from the provided index
        retriever = BM25Retriever.from_defaults(
            docstore=index.docstore,
            similarity_top_k=top_k,
            **kwargs
        )

        return retriever

    def get_retriever_info(self) -> Dict[str, Any]:
        """Get BM25 retriever information."""
        return {
            "type": "bm25",
            "description": "Keyword-based search using BM25 algorithm"
        }


class HybridRetrieverWrapper(BaseRetrieverWrapper):
    """Wrapper for hybrid retrieval combining vector and BM25 search."""

    def create_retriever(self, storage_context: StorageContext, top_k: int = 5,
                        filters: Optional[MetadataFilters] = None, index=None, **kwargs) -> BaseRetriever:
        """Create hybrid retriever."""
        # Create individual retrievers from the provided index
        vector_retriever = index.as_retriever(
            similarity_top_k=top_k,
            filters=filters
        )

        bm25_retriever = BM25Retriever.from_defaults(
            docstore=index.docstore,
            similarity_top_k=top_k
        )

        # Create hybrid retriever
        hybrid_retriever = QueryFusionRetriever(
            [vector_retriever, bm25_retriever],
            num_queries=1,
            use_async=True,
            **kwargs
        )

        return hybrid_retriever

    def get_retriever_info(self) -> Dict[str, Any]:
        """Get hybrid retriever information."""
        return {
            "type": "hybrid",
            "description": "Hybrid search combining vector similarity and BM25 keyword search"
        }


class FusionRetrieverWrapper(BaseRetrieverWrapper):
    """Wrapper for QueryFusionRetriever - advanced fusion of multiple retrievers."""

    def create_retriever(self, storage_context: StorageContext, top_k: int = 5,
                        filters: Optional[MetadataFilters] = None, index=None, **kwargs) -> BaseRetriever:
        """Create fusion retriever."""
        # Create vector retriever from the provided index
        vector_retriever = index.as_retriever(
            similarity_top_k=top_k,
            filters=filters
        )

        # Create fusion retriever with query generation
        fusion_retriever = QueryFusionRetriever(
            [vector_retriever],
            num_queries=kwargs.get("num_queries", 3),
            use_async=kwargs.get("use_async", True),
            **kwargs
        )

        return fusion_retriever

    def get_retriever_info(self) -> Dict[str, Any]:
        """Get fusion retriever information."""
        return {
            "type": "fusion",
            "description": "Query fusion retriever with automatic query expansion"
        }


class AutoRetrieverWrapper(BaseRetrieverWrapper):
    """Wrapper for automatic retriever selection based on context."""

    def create_retriever(self, storage_context: StorageContext, top_k: int = 5,
                        filters: Optional[MetadataFilters] = None, index=None, **kwargs) -> BaseRetriever:
        """Create auto retriever - defaults to vector retriever."""
        # For now, use vector retriever as default
        # This could be extended to automatically choose based on context
        vector_wrapper = VectorRetrieverWrapper()
        return vector_wrapper.create_retriever(storage_context, top_k=top_k, filters=filters, index=index, **kwargs)

    def get_retriever_info(self) -> Dict[str, Any]:
        """Get auto retriever information."""
        return {
            "type": "auto",
            "description": "Automatic retriever selection (currently defaults to vector)"
        }


# Register all retrievers with the factory
RetrieverFactory.register("vector", VectorRetrieverWrapper)
RetrieverFactory.register("bm25", BM25RetrieverWrapper)
RetrieverFactory.register("hybrid", HybridRetrieverWrapper)
RetrieverFactory.register("fusion", FusionRetrieverWrapper)
RetrieverFactory.register("auto", AutoRetrieverWrapper)
