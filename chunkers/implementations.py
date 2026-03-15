"""
Implementation of all Chonkie chunkers with unified functional interface.
Each wrapper provides a consistent API while leveraging Chonkie's capabilities.
"""

from typing import Dict, Any, Optional
from chonkie import (
    TokenChunker,
    SentenceChunker, 
    RecursiveChunker,
    SemanticChunker,
    LateChunker,
    CodeChunker,
    NeuralChunker,
    SlumberChunker,
)
from .base import BaseChunker, ChunkResult, ChunkerFactory


class TokenChunkerWrapper(BaseChunker):
    """Wrapper for Chonkie's TokenChunker - splits text into fixed-size token chunks."""
    
    def __init__(self, chunk_size: int = 2048, chunk_overlap: int = 0, **kwargs):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunker = TokenChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap, **kwargs)
    
    def chunk(self, text: str, **kwargs) -> ChunkResult:
        chunks = self.chunker.chunk(text)
        metadata = {
            "chunker_type": "token",
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "total_chunks": len(chunks)
        }
        return ChunkResult(chunks=chunks, metadata=metadata)
    
    def get_chunker_info(self) -> Dict[str, Any]:
        return {
            "type": "token", 
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap
        }


class SentenceChunkerWrapper(BaseChunker):
    """Wrapper for Chonkie's SentenceChunker - splits text into chunks based on sentences."""
    
    def __init__(self, chunk_size: int = 2048, **kwargs):
        self.chunk_size = chunk_size
        self.chunker = SentenceChunker(chunk_size=chunk_size, **kwargs)
    
    def chunk(self, text: str, **kwargs) -> ChunkResult:
        chunks = self.chunker.chunk(text)
        metadata = {
            "chunker_type": "sentence",
            "chunk_size": self.chunk_size,
            "total_chunks": len(chunks)
        }
        return ChunkResult(chunks=chunks, metadata=metadata)
    
    def get_chunker_info(self) -> Dict[str, Any]:
        return {
            "type": "sentence",
            "chunk_size": self.chunk_size
        }


class RecursiveChunkerWrapper(BaseChunker):
    """Wrapper for Chonkie's RecursiveChunker - hierarchical splitting with customizable rules."""
    
    def __init__(self, chunk_size: int = 2048, rules: Optional[Any] = None, **kwargs):
        self.chunk_size = chunk_size
        self.rules = rules
        if rules is not None:
            self.chunker = RecursiveChunker(chunk_size=chunk_size, rules=rules, **kwargs)
        else:
            self.chunker = RecursiveChunker(chunk_size=chunk_size, **kwargs)
    
    def chunk(self, text: str, **kwargs) -> ChunkResult:
        chunks = self.chunker.chunk(text)
        metadata = {
            "chunker_type": "recursive",
            "chunk_size": self.chunk_size,
            "has_custom_rules": self.rules is not None,
            "total_chunks": len(chunks)
        }
        return ChunkResult(chunks=chunks, metadata=metadata)
    
    def get_chunker_info(self) -> Dict[str, Any]:
        return {
            "type": "recursive",
            "chunk_size": self.chunk_size,
            "has_custom_rules": self.rules is not None
        }


class SemanticChunkerWrapper(BaseChunker):
    """Wrapper for Chonkie's SemanticChunker - splits based on semantic similarity."""
    
    def __init__(self, embedding_model: str = "minishlab/potion-base-8M", 
                 threshold: float = 0.5, chunk_size: int = 2048, **kwargs):
        self.embedding_model = embedding_model
        self.threshold = threshold
        self.chunk_size = chunk_size
        self.chunker = SemanticChunker(
            embedding_model=embedding_model,
            threshold=threshold, 
            chunk_size=chunk_size,
            **kwargs
        )
    
    def chunk(self, text: str, **kwargs) -> ChunkResult:
        chunks = self.chunker.chunk(text)
        metadata = {
            "chunker_type": "semantic",
            "embedding_model": self.embedding_model,
            "threshold": self.threshold,
            "chunk_size": self.chunk_size,
            "total_chunks": len(chunks)
        }
        return ChunkResult(chunks=chunks, metadata=metadata)
    
    def get_chunker_info(self) -> Dict[str, Any]:
        return {
            "type": "semantic",
            "embedding_model": self.embedding_model,
            "threshold": self.threshold,
            "chunk_size": self.chunk_size
        }


class LateChunkerWrapper(BaseChunker):
    """Wrapper for Chonkie's LateChunker - embeds text then splits for better chunk embeddings."""
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2", 
                 chunk_size: int = 2048, rules: Optional[Any] = None, **kwargs):
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.rules = rules
        init_kwargs = {
            "embedding_model": embedding_model,
            "chunk_size": chunk_size,
            **kwargs
        }
        if rules is not None:
            init_kwargs["rules"] = rules
        self.chunker = LateChunker(**init_kwargs)
    
    def chunk(self, text: str, **kwargs) -> ChunkResult:
        chunks = self.chunker.chunk(text)
        metadata = {
            "chunker_type": "late",
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "has_custom_rules": self.rules is not None,
            "total_chunks": len(chunks)
        }
        return ChunkResult(chunks=chunks, metadata=metadata)
    
    def get_chunker_info(self) -> Dict[str, Any]:
        return {
            "type": "late",
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "has_custom_rules": self.rules is not None
        }


class CodeChunkerWrapper(BaseChunker):
    """Wrapper for Chonkie's CodeChunker - splits code into structurally meaningful chunks."""
    
    def __init__(self, chunk_size: int = 2048, language: Optional[str] = None, **kwargs):
        self.chunk_size = chunk_size
        self.language = language
        init_kwargs = {"chunk_size": chunk_size, **kwargs}
        if language is not None:
            init_kwargs["language"] = language
        self.chunker = CodeChunker(**init_kwargs)
    
    def chunk(self, text: str, **kwargs) -> ChunkResult:
        chunks = self.chunker.chunk(text)
        metadata = {
            "chunker_type": "code",
            "chunk_size": self.chunk_size,
            "language": self.language,
            "total_chunks": len(chunks)
        }
        return ChunkResult(chunks=chunks, metadata=metadata)
    
    def get_chunker_info(self) -> Dict[str, Any]:
        return {
            "type": "code",
            "chunk_size": self.chunk_size,
            "language": self.language
        }


class NeuralChunkerWrapper(BaseChunker):
    """Wrapper for Chonkie's NeuralChunker - splits text using a neural model."""
    
    def __init__(self, model_name: Optional[str] = None, chunk_size: int = 2048, **kwargs):
        self.model_name = model_name
        self.chunk_size = chunk_size
        init_kwargs = {"chunk_size": chunk_size, **kwargs}
        if model_name is not None:
            init_kwargs["model_name"] = model_name
        self.chunker = NeuralChunker(**init_kwargs)
    
    def chunk(self, text: str, **kwargs) -> ChunkResult:
        chunks = self.chunker.chunk(text)
        metadata = {
            "chunker_type": "neural",
            "model_name": self.model_name,
            "chunk_size": self.chunk_size,
            "total_chunks": len(chunks)
        }
        return ChunkResult(chunks=chunks, metadata=metadata)
    
    def get_chunker_info(self) -> Dict[str, Any]:
        return {
            "type": "neural",
            "model_name": self.model_name,
            "chunk_size": self.chunk_size
        }


class SlumberChunkerWrapper(BaseChunker):
    """Wrapper for Chonkie's SlumberChunker - LLM-based semantic chunking (AgenticChunker)."""
    
    def __init__(self, llm_model: Optional[str] = None, chunk_size: int = 2048, **kwargs):
        self.llm_model = llm_model
        self.chunk_size = chunk_size
        init_kwargs = {"chunk_size": chunk_size, **kwargs}
        if llm_model is not None:
            init_kwargs["llm_model"] = llm_model
        self.chunker = SlumberChunker(**init_kwargs)
    
    def chunk(self, text: str, **kwargs) -> ChunkResult:
        chunks = self.chunker.chunk(text)
        metadata = {
            "chunker_type": "slumber",
            "llm_model": self.llm_model,
            "chunk_size": self.chunk_size,
            "total_chunks": len(chunks)
        }
        return ChunkResult(chunks=chunks, metadata=metadata)
    
    def get_chunker_info(self) -> Dict[str, Any]:
        return {
            "type": "slumber",
            "llm_model": self.llm_model,
            "chunk_size": self.chunk_size
        }


# Register all chunkers with the factory
ChunkerFactory.register("token", TokenChunkerWrapper)
ChunkerFactory.register("sentence", SentenceChunkerWrapper)
ChunkerFactory.register("recursive", RecursiveChunkerWrapper)
ChunkerFactory.register("semantic", SemanticChunkerWrapper)
ChunkerFactory.register("late", LateChunkerWrapper)
ChunkerFactory.register("code", CodeChunkerWrapper)
ChunkerFactory.register("neural", NeuralChunkerWrapper)
ChunkerFactory.register("slumber", SlumberChunkerWrapper)