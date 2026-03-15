"""
Base chunker interface and factory for unified chunking operations.
Provides functional interface to all Chonkie chunkers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any
from chonkie import Chunk


@dataclass(frozen=True)
class ChunkResult:
    """Immutable result from chunking operation."""
    chunks: List[Chunk]
    metadata: Dict[str, Any]


class BaseChunker(ABC):
    """Abstract base for all chunker wrappers."""
    
    @abstractmethod
    def chunk(self, text: str, **kwargs) -> ChunkResult:
        """
        Chunk text into semantically meaningful pieces.
        
        Args:
            text: Input text to chunk
            **kwargs: Additional chunker-specific parameters
            
        Returns:
            ChunkResult with chunks and metadata
        """
        pass
    
    @abstractmethod
    def get_chunker_info(self) -> Dict[str, Any]:
        """Get information about the chunker configuration."""
        pass


class ChunkerFactory:
    """Factory for creating chunkers based on configuration."""
    
    _chunkers: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str, chunker_class: type):
        """Register a chunker class with a name."""
        cls._chunkers[name] = chunker_class
    
    @classmethod
    def create_chunker(cls, chunker_type: str, **kwargs) -> BaseChunker:
        """
        Create a chunker instance based on type and configuration.
        
        Args:
            chunker_type: Type of chunker to create
            **kwargs: Configuration parameters for the chunker
            
        Returns:
            Configured chunker instance
        """
        if chunker_type not in cls._chunkers:
            available = ", ".join(cls._chunkers.keys())
            raise ValueError(f"Unknown chunker type: {chunker_type}. Available: {available}")
        
        chunker_class = cls._chunkers[chunker_type]
        return chunker_class(**kwargs)
    
    @classmethod
    def list_available_chunkers(cls) -> List[str]:
        """List all registered chunker types."""
        return list(cls._chunkers.keys())


def create_chunker_from_config(config: Dict[str, Any]) -> BaseChunker:
    """
    Functional interface to create chunker from configuration dictionary.
    
    Args:
        config: Configuration dictionary with 'type' and other parameters
        
    Returns:
        Configured chunker instance
    """
    chunker_type = config.pop('type')
    return ChunkerFactory.create_chunker(chunker_type, **config)