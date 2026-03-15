"""
Base retriever interface and factory for unified retriever operations.
Provides functional interface to all LlamaIndex retrievers.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from llama_index.core.retrievers import BaseRetriever
from llama_index.core import StorageContext
from llama_index.core.vector_stores.types import MetadataFilters


class BaseRetrieverWrapper(ABC):
    """Abstract base for all retriever wrappers."""

    def __init__(self, **kwargs):
        """Initialize the retriever wrapper."""
        pass

    @abstractmethod
    def create_retriever(self, storage_context: StorageContext, top_k: int = 5,
                        filters: Optional[MetadataFilters] = None, index=None, **kwargs) -> BaseRetriever:
        """
        Create a retriever from storage context.

        Args:
            storage_context: StorageContext with vector store
            top_k: Number of top results to retrieve
            filters: Optional metadata filters
            index: Pre-existing index to use for retrieval
            **kwargs: Additional parameters

        Returns:
            Configured BaseRetriever instance
        """
        pass

    @abstractmethod
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about the retriever configuration."""
        pass


class RetrieverFactory:
    """Factory for creating retriever instances based on configuration."""

    _retrievers: Dict[str, type] = {}

    @classmethod
    def register(cls, name: str, retriever_class: type):
        """Register a retriever class with a name."""
        cls._retrievers[name] = retriever_class

    @classmethod
    def create_retriever(cls, retriever_type: str, storage_context: StorageContext,
                        top_k: int = 5, filters: Optional[MetadataFilters] = None, index=None, **kwargs) -> BaseRetriever:
        """
        Create a retriever instance based on type and configuration.

        Args:
            retriever_type: Type of retriever to create
            storage_context: StorageContext with vector store
            top_k: Number of top results to retrieve
            filters: Optional metadata filters
            index: Pre-existing index to use for retrieval
            **kwargs: Configuration parameters for the retriever

        Returns:
            Configured BaseRetriever instance
        """
        if retriever_type not in cls._retrievers:
            available = ", ".join(cls._retrievers.keys())
            raise ValueError(f"Unknown retriever type: {retriever_type}. Available: {available}")

        retriever_class = cls._retrievers[retriever_type]
        wrapper = retriever_class()
        return wrapper.create_retriever(storage_context, top_k=top_k, filters=filters, index=index, **kwargs)

    @classmethod
    def list_available_retrievers(cls) -> List[str]:
        """List all registered retriever types."""
        return list(cls._retrievers.keys())


def create_retriever_from_config(config: Dict[str, Any], storage_context: StorageContext,
                                top_k: int = 5, filters: Optional[MetadataFilters] = None, index=None) -> BaseRetriever:
    """
    Functional interface to create retriever from configuration.

    Args:
        config: Retriever configuration dictionary
        storage_context: StorageContext with vector store
        top_k: Number of top results to retrieve
        filters: Optional metadata filters
        index: Pre-existing index to use for retrieval

    Returns:
        Configured BaseRetriever instance
    """
    retriever_type = config.get("retriever_type", "vector")
    # Remove retriever_type from config to avoid duplicate keyword argument
    config_copy = config.copy()
    config_copy.pop("retriever_type", None)
    return RetrieverFactory.create_retriever(
        retriever_type, storage_context, top_k=top_k, filters=filters, index=index, **config_copy
    )


def create_retriever_from_storage_context(storage_context: StorageContext, retriever_type: str = "vector",
                                        top_k: int = 5, filters: Optional[MetadataFilters] = None,
                                        index=None, **kwargs) -> BaseRetriever:
    """
    Functional interface to create retriever from storage context.

    Args:
        storage_context: StorageContext with vector store
        retriever_type: Type of retriever to create
        top_k: Number of top results to retrieve
        filters: Optional metadata filters
        index: Pre-existing index to use for retrieval
        **kwargs: Additional parameters

    Returns:
        Configured BaseRetriever instance
    """
    return RetrieverFactory.create_retriever(
        retriever_type, storage_context, top_k=top_k, filters=filters, index=index, **kwargs
    )
