"""
Base vector store interface and factory for unified vector store operations.
Provides functional interface to all LlamaIndex vector stores.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List
from llama_index.core import StorageContext


class BaseVectorStoreWrapper(ABC):
    """Abstract base for all vector store wrappers."""

    def __init__(self, **kwargs):
        """Initialize the vector store wrapper."""
        pass

    @abstractmethod
    def create_store_context(self, **kwargs) -> StorageContext:
        """
        Create a StorageContext with the vector store configured.

        Returns:
            StorageContext: Configured storage context
        """
        pass

    @abstractmethod
    def get_vector_store_info(self) -> Dict[str, Any]:
        """Get information about the vector store configuration."""
        pass


class VectorStoreFactory:
    """Factory for creating vector store instances based on configuration."""

    _vector_stores: Dict[str, type] = {}

    @classmethod
    def register(cls, name: str, vector_store_class: type):
        """Register a vector store class with a name."""
        cls._vector_stores[name] = vector_store_class

    @classmethod
    def create_vector_store(cls, vector_store_type: str, **kwargs) -> BaseVectorStoreWrapper:
        """
        Create a vector store instance based on type and configuration.

        Args:
            vector_store_type: Type of vector store to create
            **kwargs: Configuration parameters for the vector store

        Returns:
            Configured vector store instance
        """
        if vector_store_type not in cls._vector_stores:
            available = ", ".join(cls._vector_stores.keys())
            raise ValueError(f"Unknown vector store type: {vector_store_type}. Available: {available}")

        vector_store_class = cls._vector_stores[vector_store_type]
        return vector_store_class(**kwargs)

    @classmethod
    def list_available_vector_stores(cls) -> List[str]:
        """List all registered vector store types."""
        return list(cls._vector_stores.keys())


def create_vector_store_from_config(config: Dict[str, Any]) -> BaseVectorStoreWrapper:
    """
    Functional interface to create vector store from configuration dictionary.

    Args:
        config: Configuration dictionary with 'type' and other parameters

    Returns:
        Configured vector store instance
    """
    from config.vector_store_configs import VectorStoreConfig

    # Create VectorStoreConfig from dict to get processed parameters
    vector_store_config = VectorStoreConfig.from_dict(config)
    vector_store_type = vector_store_config.type
    kwargs = vector_store_config.get_store_kwargs()

    return VectorStoreFactory.create_vector_store(vector_store_type, **kwargs)


def create_store_context_from_config(config: Dict[str, Any]) -> StorageContext:
    """
    Functional interface to create storage context from configuration.

    Args:
        config: Vector store configuration dictionary

    Returns:
        Configured StorageContext
    """
    vector_store = create_vector_store_from_config(config)
    return vector_store.create_store_context()
