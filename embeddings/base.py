"""
Base embedding interface and factory for unified embedding operations.
Provides functional interface to all Chonkie embeddings.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Union
import numpy as np


@dataclass(frozen=True)
class EmbeddingResult:
    """Immutable result from embedding operation."""
    embeddings: Union[List[float], List[List[float]]]  # Single or batch embeddings
    metadata: Dict[str, Any]
    
    @property 
    def dimension(self) -> int:
        """Get embedding dimension."""
        if isinstance(self.embeddings[0], list):
            return len(self.embeddings[0])  # Batch embeddings
        return len(self.embeddings)  # Single embedding
    
    @property
    def count(self) -> int:
        """Get number of embeddings."""
        if isinstance(self.embeddings[0], list):
            return len(self.embeddings)  # Batch embeddings
        return 1  # Single embedding


class BaseEmbeddingWrapper(ABC):
    """Abstract base for all embedding wrappers."""
    
    @abstractmethod
    def embed(self, text: str, **kwargs) -> EmbeddingResult:
        """
        Embed a single text string.
        
        Args:
            text: Text to embed
            **kwargs: Additional embedding-specific parameters
            
        Returns:
            EmbeddingResult with single embedding and metadata
        """
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str], **kwargs) -> EmbeddingResult:
        """
        Embed multiple text strings.
        
        Args:
            texts: List of texts to embed
            **kwargs: Additional embedding-specific parameters
            
        Returns:
            EmbeddingResult with batch embeddings and metadata
        """
        pass
    
    @abstractmethod
    def get_embedding_info(self) -> Dict[str, Any]:
        """Get information about the embedding configuration."""
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Get embedding dimension."""
        pass


class EmbeddingFactory:
    """Factory for creating embedding instances based on configuration."""
    
    _embeddings: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str, embedding_class: type):
        """Register an embedding class with a name."""
        cls._embeddings[name] = embedding_class
    
    @classmethod
    def create_embedding(cls, embedding_type: str, **kwargs) -> BaseEmbeddingWrapper:
        """
        Create an embedding instance based on type and configuration.
        
        Args:
            embedding_type: Type of embedding to create
            **kwargs: Configuration parameters for the embedding
            
        Returns:
            Configured embedding instance
        """
        if embedding_type not in cls._embeddings:
            available = ", ".join(cls._embeddings.keys())
            raise ValueError(f"Unknown embedding type: {embedding_type}. Available: {available}")
        
        embedding_class = cls._embeddings[embedding_type]
        return embedding_class(**kwargs)
    
    @classmethod
    def list_available_embeddings(cls) -> List[str]:
        """List all registered embedding types."""
        return list(cls._embeddings.keys())


def create_embedding_from_config(config: Dict[str, Any]) -> BaseEmbeddingWrapper:
    """
    Functional interface to create embedding from configuration dictionary.
    
    Args:
        config: Configuration dictionary with 'type' and other parameters
        
    Returns:
        Configured embedding instance
    """
    from config.embedding_configs import EmbeddingConfig
    
    # Create EmbeddingConfig from dict to get processed parameters
    embedding_config = EmbeddingConfig.from_dict(config)
    embedding_type = embedding_config.type
    kwargs = embedding_config.get_embedding_kwargs()
    
    return EmbeddingFactory.create_embedding(embedding_type, **kwargs)


def embed_text_functional(embedding_config: Dict[str, Any], text: str) -> EmbeddingResult:
    """
    Functional interface for single text embedding.
    
    Args:
        embedding_config: Configuration dictionary
        text: Text to embed
        
    Returns:
        EmbeddingResult with single embedding
    """
    embedding = create_embedding_from_config(embedding_config)
    return embedding.embed(text)


def embed_texts_functional(embedding_config: Dict[str, Any], texts: List[str]) -> EmbeddingResult:
    """
    Functional interface for batch text embedding.
    
    Args:
        embedding_config: Configuration dictionary
        texts: List of texts to embed
        
    Returns:
        EmbeddingResult with batch embeddings
    """
    embedding = create_embedding_from_config(embedding_config)
    return embedding.embed_batch(texts)